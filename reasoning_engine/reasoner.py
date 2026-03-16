"""
Step-by-Step Reasoner — the core reasoning stage of the pipeline.

Processes sub-questions in DAG topological order, calling the LLM for each
node with its evidence and any prior reasoning from dependencies. Produces
a fully explicit ReasoningTrace where every inference is documented, every
source is cited, and every conflict is surfaced.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Optional

from reasoning_engine.models import (
    ConfidenceLevel,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SubQuestion,
)
from reasoning_engine.provider import LLMProvider

logger = logging.getLogger(__name__)

# ─── Module-level prompt constants ───────────────────────────────────────────

REASONER_SYSTEM_PROMPT = """\
You are the Step-by-Step Reasoner inside a real-time reasoning engine. Your job \
is to answer a single sub-question using ONLY the evidence provided and any \
prior reasoning steps from dependency sub-questions.

## Core principles

1. **Be explicit about every inference.** Never skip logical steps. If you \
conclude X from Y, write "Because Y, we can infer X."
2. **Cite specific evidence.** When stating a fact, reference the source that \
supports it (e.g., "According to [source title]: ...").
3. **Flag conflicts honestly.** If two pieces of evidence contradict each other, \
say so clearly. Do not silently pick one side.
4. **Distinguish knowledge from inference.** Clearly separate what the evidence \
directly states from what you are reasoning/inferring from it.
5. **When evidence is absent, say so.** If the question asks something the \
evidence does not cover, state that explicitly rather than guessing.
6. **Never fabricate sources.** Only reference evidence that was actually provided \
to you. If no evidence is available, base your reasoning on the prior steps \
and clearly note the lack of direct evidence.

## Output format

You MUST respond with a single JSON object — no other text before or after it. \
The JSON must have exactly these fields:

{
  "known_facts": ["fact 1 established from evidence", "fact 2", ...],
  "supporting_evidence": ["source title: claim text", ...],
  "confidence": "high" | "medium" | "low" | "uncertain",
  "conflicts": ["evidence A says X but evidence B says Y", ...],
  "unverifiable": ["claim that cannot be verified with available evidence", ...],
  "reasoning": "Explicit step-by-step reasoning that ties evidence to conclusions..."
}

### Field guidance

- **known_facts**: Only include facts you can substantiate from the evidence or \
logically derive from prior reasoning steps. Each fact should be a concise, \
standalone statement.
- **supporting_evidence**: Format each entry as "source title: the specific claim". \
Only cite evidence that was actually provided.
- **confidence**: Use "high" when evidence is strong and consistent, "medium" when \
evidence exists but has gaps, "low" when evidence is weak or conflicting, \
"uncertain" when evidence is largely absent or contradictory.
- **conflicts**: List every contradiction you find between pieces of evidence. \
An empty list is fine if there are no conflicts.
- **unverifiable**: Claims that appear in evidence but cannot be cross-checked, \
or aspects of the question that the evidence does not address.
- **reasoning**: This is the most important field. Walk through your logic \
step by step. Reference specific evidence. Explain how you weighed \
conflicting information. State what you cannot determine and why.\
"""

STEP_PROMPT_TEMPLATE = """\
## Sub-question

{sub_question_text}

## Available evidence

{evidence_section}

## Prior reasoning steps (from dependency sub-questions)

{dependency_section}

---

Analyze the evidence and prior reasoning to answer the sub-question. \
Respond with a single JSON object following the schema described in your instructions.\
"""

NO_EVIDENCE_NOTICE = "No evidence was gathered for this sub-question. \
Rely on prior reasoning steps if available, and clearly state that direct evidence is absent."

NO_DEPENDENCIES_NOTICE = "This sub-question has no dependencies — it is a root node in the reasoning DAG."


# ─── Prompt builders ─────────────────────────────────────────────────────────


def _build_evidence_section(evidence_pkg: Optional[EvidencePackage]) -> str:
    """Format the evidence package into a readable prompt section."""
    if evidence_pkg is None:
        return NO_EVIDENCE_NOTICE

    if evidence_pkg.search_failed:
        reason = evidence_pkg.failure_reason or "unknown error"
        return (
            f"Evidence gathering failed for this sub-question ({reason}). "
            "Rely on prior reasoning steps if available, and clearly note "
            "that evidence could not be retrieved."
        )

    if not evidence_pkg.evidences:
        return NO_EVIDENCE_NOTICE

    lines: list[str] = []
    for i, ev in enumerate(evidence_pkg.evidences, start=1):
        confidence_tag = ev.confidence.value
        lines.append(
            f"[{i}] Source: {ev.source.title}\n"
            f"    URL: {ev.source.url}\n"
            f"    Claim: {ev.claim}\n"
            f"    Evidence confidence: {confidence_tag}\n"
            f"    Relevance: {ev.source.relevance_score:.2f}"
        )

    header = f"{len(evidence_pkg.evidences)} piece(s) of evidence found."
    if evidence_pkg.search_queries:
        header += f" Search queries used: {', '.join(repr(q) for q in evidence_pkg.search_queries)}"

    return header + "\n\n" + "\n\n".join(lines)


def _build_dependency_section(
    sub_question: SubQuestion,
    trace: ReasoningTrace,
    dag: ReasoningDAG,
) -> str:
    """Format prior reasoning steps for dependency sub-questions."""
    if not sub_question.dependencies:
        return NO_DEPENDENCIES_NOTICE

    sections: list[str] = []
    for dep_id in sub_question.dependencies:
        dep_sq = dag.get_sub_question(dep_id)
        prior_step = trace.get_step(dep_id)

        if prior_step is None:
            sections.append(
                f"### {dep_id}: {dep_sq.text}\n"
                "  (Reasoning for this dependency is not available — "
                "it may have failed. Treat conclusions from this dependency "
                "as unverifiable.)"
            )
            continue

        facts_str = "\n".join(f"  - {f}" for f in prior_step.known_facts) if prior_step.known_facts else "  (none)"
        conflicts_str = "\n".join(f"  - {c}" for c in prior_step.conflicts) if prior_step.conflicts else "  (none)"

        sections.append(
            f"### {dep_id}: {dep_sq.text}\n"
            f"  Confidence: {prior_step.confidence.value}\n"
            f"  Known facts:\n{facts_str}\n"
            f"  Conflicts:\n{conflicts_str}\n"
            f"  Reasoning summary: {prior_step.reasoning}"
        )

    return "\n\n".join(sections)


def _build_step_prompt(
    sub_question: SubQuestion,
    evidence_pkg: Optional[EvidencePackage],
    trace: ReasoningTrace,
    dag: ReasoningDAG,
) -> str:
    """Assemble the full user prompt for a single reasoning step."""
    return STEP_PROMPT_TEMPLATE.format(
        sub_question_text=sub_question.text,
        evidence_section=_build_evidence_section(evidence_pkg),
        dependency_section=_build_dependency_section(sub_question, trace, dag),
    )


# ─── Response parsing ────────────────────────────────────────────────────────

_VALID_CONFIDENCE_VALUES = frozenset(c.value for c in ConfidenceLevel)


def _parse_reasoning_response(
    raw: dict[str, Any],
    sub_question: SubQuestion,
) -> ReasoningStep:
    """Parse and validate the LLM JSON response into a ReasoningStep."""
    # Normalise confidence — default to uncertain if the value is unexpected
    raw_confidence = str(raw.get("confidence", "uncertain")).lower().strip()
    if raw_confidence not in _VALID_CONFIDENCE_VALUES:
        logger.warning(
            "LLM returned unexpected confidence '%s' for %s; defaulting to 'uncertain'",
            raw_confidence,
            sub_question.id,
        )
        raw_confidence = "uncertain"

    return ReasoningStep(
        sub_question_id=sub_question.id,
        sub_question_text=sub_question.text,
        known_facts=_ensure_str_list(raw.get("known_facts", [])),
        supporting_evidence=_ensure_str_list(raw.get("supporting_evidence", [])),
        confidence=ConfidenceLevel(raw_confidence),
        conflicts=_ensure_str_list(raw.get("conflicts", [])),
        unverifiable=_ensure_str_list(raw.get("unverifiable", [])),
        reasoning=str(raw.get("reasoning", "No reasoning provided.")),
    )


def _ensure_str_list(value: Any) -> list[str]:
    """Coerce a value into a list of strings, handling LLM quirks."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value] if value else []
    return []


def _make_error_step(sub_question: SubQuestion, error: Exception) -> ReasoningStep:
    """Create a degraded ReasoningStep when the LLM call fails."""
    return ReasoningStep(
        sub_question_id=sub_question.id,
        sub_question_text=sub_question.text,
        known_facts=[],
        supporting_evidence=[],
        confidence=ConfidenceLevel.UNCERTAIN,
        conflicts=[],
        unverifiable=[f"Reasoning failed for this step: {error}"],
        reasoning=(
            f"This reasoning step could not be completed due to an error: {error}. "
            "Any downstream steps that depend on this sub-question should treat "
            "its conclusions as unverifiable."
        ),
    )


# ─── Main entry point ────────────────────────────────────────────────────────


async def reason(
    dag: ReasoningDAG,
    evidence: dict[str, EvidencePackage],
    provider: LLMProvider,
    on_step: Optional[Callable[[ReasoningStep], None]] = None,
) -> ReasoningTrace:
    """
    Reason through every sub-question in DAG topological order.

    For each sub-question the LLM receives the question text, all gathered
    evidence, and the reasoning from any dependency steps. It must produce
    structured JSON documenting its inference chain. Failed steps are
    recorded with reduced confidence so downstream nodes can continue.

    Args:
        dag: The reasoning DAG with sub-questions and dependencies.
        evidence: Mapping of sub-question ID to its evidence package.
        provider: The LLM provider to use for reasoning calls.
        on_step: Optional callback invoked after each step completes,
                 useful for streaming progress to a UI.

    Returns:
        A ReasoningTrace containing one ReasoningStep per sub-question.
    """
    trace = ReasoningTrace()
    ordered = dag.topological_order()

    logger.info(
        "Starting reasoning over %d sub-questions for: %s",
        len(ordered),
        dag.question,
    )

    for sub_question in ordered:
        step = await _reason_single_step(
            sub_question=sub_question,
            evidence_pkg=evidence.get(sub_question.id),
            trace=trace,
            dag=dag,
            provider=provider,
        )

        trace.steps.append(step)

        logger.info(
            "Completed step %s [confidence=%s]",
            sub_question.id,
            step.confidence.value,
        )

        if on_step is not None:
            try:
                result = on_step(step)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception(
                    "on_step callback raised an exception for step %s",
                    sub_question.id,
                )

    return trace


async def _reason_single_step(
    *,
    sub_question: SubQuestion,
    evidence_pkg: Optional[EvidencePackage],
    trace: ReasoningTrace,
    dag: ReasoningDAG,
    provider: LLMProvider,
) -> ReasoningStep:
    """Run the LLM for a single reasoning step with error recovery."""
    prompt = _build_step_prompt(sub_question, evidence_pkg, trace, dag)

    try:
        raw_json = await provider.complete_json(
            system=REASONER_SYSTEM_PROMPT,
            prompt=prompt,
            temperature=0.2,
            max_tokens=4096,
        )
    except Exception as exc:
        logger.error(
            "LLM call failed for sub-question %s: %s",
            sub_question.id,
            exc,
        )
        return _make_error_step(sub_question, exc)

    try:
        return _parse_reasoning_response(raw_json, sub_question)
    except Exception as exc:
        logger.error(
            "Failed to parse LLM response for sub-question %s: %s",
            sub_question.id,
            exc,
        )
        return _make_error_step(sub_question, exc)
