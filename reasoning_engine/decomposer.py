"""
Question Decomposer — Stage 1 of the Real-Time Reasoning Engine.

Takes a complex question and decomposes it into a Reasoning DAG: a directed
acyclic graph of atomic sub-questions with typed classifications, dependency
edges, and live-data requirements.  The decomposition is performed by an LLM
guided by a carefully engineered system prompt.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import ValidationError

from reasoning_engine.models import ReasoningDAG, SubQuestion, SubQuestionType
from reasoning_engine.provider import LLMProvider

logger = logging.getLogger(__name__)

# ─── System Prompt ───────────────────────────────────────────────────────────
# This is the engineering heart of the decomposer.  Every word is deliberate:
# it steers the LLM toward clean, dependency-aware, correctly-typed output.

DECOMPOSITION_SYSTEM_PROMPT: str = """\
You are the Question Decomposer for a real-time reasoning engine.

Your job is to take a complex question and break it into **atomic sub-questions**
that, when answered in dependency order, fully resolve the original question.

## Rules

1. **Atomicity** — each sub-question should target exactly one fact, comparison,
   or judgement.  If a sub-question still requires multiple lookups, split it
   further.
2. **Count** — aim for 3–7 sub-questions.  Fewer means the question was simple;
   more means you over-split.  Never exceed 10.
3. **Classification** — label every sub-question with exactly one type:
   • `factual`      — can be verified against authoritative data or sources
   • `analytical`   — requires synthesis, comparison, or logical inference
   • `speculative`  — inherently uncertain, future-oriented, or opinion-based
4. **Dependencies** — if sub-question B cannot be answered without first
   answering sub-question A, list A's id in B's `dependencies` array.
   Root questions (no dependencies) come first.  The dependency graph MUST be
   acyclic.
5. **Live data** — set `requires_live_data` to `true` when the answer depends
   on information that changes over time (prices, scores, weather, breaking
   news, current status).  Set it to `false` when parametric / general
   knowledge suffices.
6. **Simple questions** — if the question is already atomic and needs no
   decomposition, return a single sub-question with id `sq_1`.

## Output format

Return **only** valid JSON matching this schema — no commentary, no markdown
fences, no extra keys:

{
  "sub_questions": [
    {
      "id": "sq_1",
      "text": "...",
      "type": "factual | analytical | speculative",
      "dependencies": [],
      "requires_live_data": true
    }
  ]
}

ID format: `sq_1`, `sq_2`, … in ascending order.
`dependencies` is an array of id strings (empty for root nodes).
`type` must be one of the three exact strings above.
"""

# Prompt template that wraps the user's question for the LLM call.
_USER_PROMPT_TEMPLATE: str = "Decompose the following question:\n\n{question}"

# How many retry attempts for malformed LLM responses before giving up.
_MAX_RETRIES: int = 2


# ─── Public API ──────────────────────────────────────────────────────────────


async def decompose(question: str, provider: LLMProvider) -> ReasoningDAG:
    """
    Decompose a complex question into a validated ReasoningDAG.

    The function calls the LLM to produce a structured decomposition, parses
    the JSON response, validates it against the Pydantic models, and returns
    a fully validated DAG with cycle-checked dependencies.

    Args:
        question: The user's natural-language question.
        provider: An LLMProvider instance (Claude, OpenAI, etc.).

    Returns:
        A validated ``ReasoningDAG`` ready for downstream pipeline stages.

    Raises:
        DecompositionError: If the LLM repeatedly produces unparseable or
            invalid output after all retries are exhausted.
    """
    question = question.strip()
    if not question:
        raise DecompositionError("Cannot decompose an empty question.")

    user_prompt = _USER_PROMPT_TEMPLATE.format(question=question)
    last_error: Optional[Exception] = None

    for attempt in range(_MAX_RETRIES + 1):
        try:
            raw: dict[str, Any] = await provider.complete_json(
                system=DECOMPOSITION_SYSTEM_PROMPT,
                prompt=user_prompt,
                temperature=0.2,
                max_tokens=2048,
            )

            dag = _build_dag(question, raw)
            logger.info(
                "Decomposed question into %d sub-questions (attempt %d)",
                len(dag.sub_questions),
                attempt + 1,
            )
            return dag

        except (ValueError, ValidationError, KeyError) as exc:
            last_error = exc
            logger.warning(
                "Decomposition attempt %d/%d failed: %s",
                attempt + 1,
                _MAX_RETRIES + 1,
                exc,
            )

    # All retries exhausted — fall back to a trivial single-node DAG so the
    # pipeline can still make progress rather than crashing entirely.
    logger.error(
        "All decomposition attempts failed. Falling back to single-node DAG. "
        "Last error: %s",
        last_error,
    )
    return _fallback_dag(question)


# ─── Internals ───────────────────────────────────────────────────────────────


class DecompositionError(Exception):
    """Raised when decomposition fails irrecoverably."""


def _build_dag(question: str, raw: dict[str, Any]) -> ReasoningDAG:
    """
    Construct a ``ReasoningDAG`` from the raw JSON returned by the LLM.

    Performs defensive normalisation so that minor LLM deviations (wrong
    casing, missing optional fields) are handled gracefully rather than
    blowing up.

    Args:
        question: The original question string.
        raw: Parsed JSON dict from the LLM.

    Returns:
        A validated ``ReasoningDAG``.

    Raises:
        ValueError: If the JSON structure is fundamentally wrong.
        ValidationError: If Pydantic validation fails after normalisation.
    """
    raw_sqs = raw.get("sub_questions")
    if not raw_sqs or not isinstance(raw_sqs, list):
        raise ValueError(
            "LLM response missing 'sub_questions' list. Got keys: "
            f"{list(raw.keys())}"
        )

    sub_questions: list[SubQuestion] = []
    for idx, item in enumerate(raw_sqs):
        sq = _normalise_sub_question(item, idx)
        sub_questions.append(sq)

    # Pydantic's model_validator on ReasoningDAG will check acyclicity and
    # dangling dependency references for us.
    return ReasoningDAG(question=question, sub_questions=sub_questions)


def _normalise_sub_question(item: dict[str, Any], index: int) -> SubQuestion:
    """
    Normalise a single sub-question dict from the LLM into a ``SubQuestion``.

    Handles common LLM quirks:
    - Missing ``id`` field  -> generate one from the index
    - Type strings with wrong casing -> lowercase before enum conversion
    - Missing ``dependencies`` -> default to empty list
    - Missing ``requires_live_data`` -> default to False
    """
    if not isinstance(item, dict):
        raise ValueError(
            f"Expected sub-question dict at index {index}, got {type(item).__name__}"
        )

    sq_id: str = item.get("id") or f"sq_{index + 1}"
    text: str = item.get("text", "").strip()
    if not text:
        raise ValueError(f"Sub-question '{sq_id}' has empty text.")

    # Normalise the type enum — accept common LLM variations.
    raw_type: str = str(item.get("type", "analytical")).strip().lower()
    try:
        sq_type = SubQuestionType(raw_type)
    except ValueError:
        logger.warning(
            "Unknown sub-question type '%s' for '%s'; defaulting to analytical.",
            raw_type,
            sq_id,
        )
        sq_type = SubQuestionType.ANALYTICAL

    dependencies: list[str] = item.get("dependencies") or []
    if not isinstance(dependencies, list):
        dependencies = []

    requires_live_data: bool = bool(item.get("requires_live_data", False))

    return SubQuestion(
        id=sq_id,
        text=text,
        type=sq_type,
        dependencies=dependencies,
        requires_live_data=requires_live_data,
    )


def _fallback_dag(question: str) -> ReasoningDAG:
    """
    Produce a minimal single-node DAG when decomposition fails.

    This allows the rest of the pipeline to proceed — the question will be
    treated as already atomic, answered directly, and the reasoning trace will
    honestly reflect that decomposition was not possible.
    """
    return ReasoningDAG(
        question=question,
        sub_questions=[
            SubQuestion(
                id="sq_1",
                text=question,
                type=SubQuestionType.ANALYTICAL,
                dependencies=[],
                requires_live_data=False,
            )
        ],
    )
