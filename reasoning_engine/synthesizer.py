"""
Answer Synthesizer — combines sub-answers into a final coherent response.

Takes the complete reasoning artefacts (DAG, trace, uncertainty analysis,
evidence) and produces a SynthesizedAnswer with inline citations, a
confidence badge, and the full audit trail attached.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from reasoning_engine.models import (
    Citation,
    ConfidenceBadge,
    EvidencePackage,
    ReasoningDAG,
    ReasoningTrace,
    SynthesizedAnswer,
    UncertaintyAnalysis,
)
from reasoning_engine.provider import LLMProvider

logger = logging.getLogger(__name__)

# ─── Constants / Prompt Templates ────────────────────────────────────────────

SYNTHESIS_SYSTEM_PROMPT = """\
You are the final-stage synthesizer of a multi-step reasoning engine. Your job \
is to combine the results of several reasoning steps into a single, coherent, \
well-structured answer for the user.

## Rules

1. **Every factual claim must have an inline citation** using the bracket \
notation [N] that corresponds to the citation list provided. If a claim is \
supported by multiple sources, cite all of them (e.g. [1][3]).
2. **Acknowledge uncertainty explicitly.** If evidence is weak, conflicting, \
or absent, say so clearly rather than hedging with vague language.
3. **Do not overstate confidence.** It is better to say "evidence suggests" \
than "it is certain" unless the evidence truly warrants certainty.
4. **Structure the answer clearly.** Use short paragraphs. Lead with the \
direct answer, then provide supporting detail.
5. **Surface the most critical uncertainties.** In your key_uncertainties \
list, highlight anything the user should be aware of before relying on \
this answer.
6. If no citations are available, note that the answer is based on general \
knowledge and may not reflect the latest information.

## Output format

Return **only** a JSON object with exactly these keys:

```json
{
  "answer_text": "The answer with [1] inline citations [2]...",
  "key_uncertainties": ["uncertainty 1", "uncertainty 2"]
}
```

Do not include any text outside the JSON object.\
"""

USER_PROMPT_TEMPLATE = """\
## Original Question
{question}

## Confidence Assessment
- Overall confidence: {overall_confidence:.0%} ({confidence_badge})
- Weakest links: {weakest_links}

## Uncertainty Flags
{uncertainty_flags}

## Reasoning Steps
{reasoning_steps}

## Available Citations
{citations_block}

---

Now synthesize a final answer. Remember: cite every factual claim with [N], \
acknowledge uncertainty, and do not overstate confidence.\
"""

NO_CITATIONS_NOTE = (
    "No external sources were retrieved. The answer relies entirely on "
    "parametric (built-in) knowledge. Note this limitation in your response."
)


# ─── Citation Registry ───────────────────────────────────────────────────────


def _build_citation_registry(
    evidence: dict[str, EvidencePackage],
) -> list[Citation]:
    """Collect unique sources across all evidence packages and assign citation numbers.

    Uniqueness is determined by source URL. The first occurrence of each URL
    wins its claim text and title.
    """
    seen_urls: dict[str, Citation] = {}
    index = 1

    for package in evidence.values():
        for ev in package.evidences:
            url = ev.source.url
            if url not in seen_urls:
                seen_urls[url] = Citation(
                    index=index,
                    claim=ev.claim,
                    source_url=url,
                    source_title=ev.source.title,
                )
                index += 1

    return list(seen_urls.values())


# ─── Prompt Construction ─────────────────────────────────────────────────────


def _format_reasoning_steps(trace: ReasoningTrace) -> str:
    """Render each reasoning step into a readable block for the prompt."""
    if not trace.steps:
        return "(No reasoning steps recorded.)"

    parts: list[str] = []
    for step in trace.steps:
        conflicts_str = (
            "; ".join(step.conflicts) if step.conflicts else "None"
        )
        unverifiable_str = (
            "; ".join(step.unverifiable) if step.unverifiable else "None"
        )
        block = (
            f"### {step.sub_question_id}: {step.sub_question_text}\n"
            f"- Confidence: {step.confidence.value}\n"
            f"- Known facts: {'; '.join(step.known_facts) if step.known_facts else 'None'}\n"
            f"- Supporting evidence: {'; '.join(step.supporting_evidence) if step.supporting_evidence else 'None'}\n"
            f"- Conflicts: {conflicts_str}\n"
            f"- Unverifiable: {unverifiable_str}\n"
            f"- Reasoning: {step.reasoning}"
        )
        parts.append(block)

    return "\n\n".join(parts)


def _format_citations_block(citations: list[Citation]) -> str:
    """Render the citation list so the LLM knows which [N] to use."""
    if not citations:
        return NO_CITATIONS_NOTE

    lines: list[str] = []
    for c in citations:
        lines.append(f"[{c.index}] {c.source_title} — {c.source_url} (claim: {c.claim})")
    return "\n".join(lines)


def _format_uncertainty_flags(uncertainty: UncertaintyAnalysis) -> str:
    """Render uncertainty flags into readable text."""
    if not uncertainty.flags:
        return "(No specific uncertainty flags raised.)"

    lines: list[str] = []
    for flag in uncertainty.flags:
        severity_label = (
            "HIGH" if flag.severity >= 0.7 else "MEDIUM" if flag.severity >= 0.4 else "LOW"
        )
        lines.append(
            f"- [{severity_label}] ({flag.type.value}) {flag.message}"
        )
    return "\n".join(lines)


def _build_user_prompt(
    question: str,
    dag: ReasoningDAG,
    trace: ReasoningTrace,
    uncertainty: UncertaintyAnalysis,
    citations: list[Citation],
) -> str:
    """Assemble the full user prompt for the synthesis LLM call."""
    weakest_links_str = (
        ", ".join(uncertainty.weakest_links)
        if uncertainty.weakest_links
        else "None identified"
    )

    return USER_PROMPT_TEMPLATE.format(
        question=question,
        overall_confidence=uncertainty.overall_confidence,
        confidence_badge=uncertainty.confidence_badge.value,
        weakest_links=weakest_links_str,
        uncertainty_flags=_format_uncertainty_flags(uncertainty),
        reasoning_steps=_format_reasoning_steps(trace),
        citations_block=_format_citations_block(citations),
    )


# ─── Public API ──────────────────────────────────────────────────────────────


async def synthesize(
    question: str,
    dag: ReasoningDAG,
    trace: ReasoningTrace,
    uncertainty: UncertaintyAnalysis,
    evidence: dict[str, EvidencePackage],
    provider: LLMProvider,
) -> SynthesizedAnswer:
    """Combine all reasoning artefacts into a final, citable answer.

    Parameters
    ----------
    question:
        The original user question.
    dag:
        The decomposition plan (sub-questions and dependencies).
    trace:
        The step-by-step reasoning chain.
    uncertainty:
        Quantified uncertainty analysis across the reasoning chain.
    evidence:
        Mapping of sub-question ID to its gathered evidence package.
    provider:
        The LLM provider used for the synthesis call.

    Returns
    -------
    SynthesizedAnswer
        The final answer with inline citations, confidence badge, and full
        audit trail.
    """
    start_time = time.monotonic()

    # 1. Build citation registry
    citations = _build_citation_registry(evidence)
    logger.info("Built citation registry with %d unique sources.", len(citations))

    # 2. Build prompt
    user_prompt = _build_user_prompt(question, dag, trace, uncertainty, citations)

    # 3. Call LLM for synthesis
    llm_response: dict[str, Any] = await provider.complete_json(
        system=SYNTHESIS_SYSTEM_PROMPT,
        prompt=user_prompt,
        temperature=0.2,
        max_tokens=4096,
    )

    answer_text: str = llm_response.get("answer_text", "")
    key_uncertainties: list[str] = llm_response.get("key_uncertainties", [])

    if not answer_text:
        logger.warning("LLM returned empty answer_text; falling back to raw response.")
        answer_text = str(llm_response)

    elapsed = time.monotonic() - start_time

    # 4. Construct SynthesizedAnswer
    return SynthesizedAnswer(
        question=question,
        answer_text=answer_text,
        confidence_badge=uncertainty.confidence_badge,
        citations=citations,
        key_uncertainties=key_uncertainties,
        reasoning_dag=dag,
        reasoning_trace=trace,
        uncertainty_analysis=uncertainty,
        metadata={
            "synthesis_time_seconds": round(elapsed, 3),
            "provider": provider.name,
            "model": provider.model,
            "citation_count": len(citations),
        },
    )
