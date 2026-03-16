"""
Uncertainty Quantification for the Real-Time Reasoning Engine.

Pure computation module — no LLM calls, no side effects. Aggregates confidence
across the reasoning chain, identifies weakest links, computes overall
confidence, and classifies uncertainty as epistemic vs aleatoric.

Confidence propagation follows the DAG structure: a node's propagated
confidence is bounded by the weakest dependency feeding into it, ensuring
that low-confidence upstream evidence correctly dampens downstream certainty.
"""

from __future__ import annotations

import math

from reasoning_engine.models import (
    ConfidenceLevel,
    ReasoningDAG,
    ReasoningTrace,
    SubQuestion,
    SubQuestionType,
    UncertaintyAnalysis,
    UncertaintyFlag,
    UncertaintyType,
)


def analyze_uncertainty(trace: ReasoningTrace, dag: ReasoningDAG) -> UncertaintyAnalysis:
    """
    Compute a full uncertainty analysis for a completed reasoning chain.

    Propagates confidence through the DAG in topological order, identifies
    weakest links, classifies uncertainty types, and produces human-readable
    flags for the user.

    Args:
        trace: The completed reasoning trace with per-step confidence.
        dag: The reasoning DAG defining sub-question dependencies.

    Returns:
        UncertaintyAnalysis with overall confidence, per-step propagated
        scores, weakest-link IDs, and uncertainty flags.
    """
    # Edge case: empty trace or empty DAG
    if not trace.steps or not dag.sub_questions:
        return UncertaintyAnalysis(
            overall_confidence=0.0,
            per_step_confidence={},
            weakest_links=[],
            flags=[],
        )

    per_step_confidence = _propagate_confidence(trace, dag)
    leaf_ids = _find_leaf_nodes(dag)
    overall_confidence = _compute_overall_confidence(per_step_confidence, leaf_ids)
    weakest_links = _find_weakest_links(per_step_confidence)
    flags = _classify_uncertainty(trace, dag, per_step_confidence)

    # Check for conflicts even when all steps are HIGH confidence
    conflict_flags = _detect_conflict_flags(trace, per_step_confidence)
    flags.extend(conflict_flags)

    return UncertaintyAnalysis(
        overall_confidence=overall_confidence,
        per_step_confidence=per_step_confidence,
        weakest_links=weakest_links,
        flags=flags,
    )


# ─── Confidence Propagation ──────────────────────────────────────────────────


def _propagate_confidence(
    trace: ReasoningTrace,
    dag: ReasoningDAG,
) -> dict[str, float]:
    """
    Propagate confidence through the DAG in topological order.

    For each node:
        propagated_confidence = min(own_confidence, min(dependency_confidences))

    Processing in topological order guarantees that every dependency's
    propagated confidence is already computed before it is needed.

    Args:
        trace: The reasoning trace containing per-step confidence levels.
        dag: The reasoning DAG with dependency structure.

    Returns:
        Mapping of sub-question ID to propagated confidence score.
    """
    propagated: dict[str, float] = {}
    sq_map: dict[str, SubQuestion] = {sq.id: sq for sq in dag.sub_questions}

    for sq in dag.topological_order():
        step = trace.get_step(sq.id)

        # Own confidence: use the step's confidence if available, else UNCERTAIN
        own_score = step.confidence.score if step is not None else ConfidenceLevel.UNCERTAIN.score

        if not sq.dependencies:
            # Root node — no dependencies to constrain it
            propagated[sq.id] = own_score
        else:
            # Propagated confidence is bounded by the weakest dependency
            dep_scores = [
                propagated[dep_id]
                for dep_id in sq.dependencies
                if dep_id in propagated
            ]
            if dep_scores:
                propagated[sq.id] = min(own_score, min(dep_scores))
            else:
                # Dependencies exist but none were computed (should not happen
                # with correct topological ordering, but handle defensively)
                propagated[sq.id] = own_score

    return propagated


# ─── Leaf Node Detection ─────────────────────────────────────────────────────


def _find_leaf_nodes(dag: ReasoningDAG) -> list[str]:
    """
    Identify leaf nodes in the DAG — nodes with no dependents.

    Leaf nodes are the terminal outputs of reasoning; their confidence
    scores are what matter most for the final answer.

    Args:
        dag: The reasoning DAG.

    Returns:
        List of sub-question IDs that have no dependents. If none are
        found (degenerate graph), returns all node IDs.
    """
    has_dependents: set[str] = set()
    for sq in dag.sub_questions:
        for dep_id in sq.dependencies:
            has_dependents.add(dep_id)

    leaves = [sq.id for sq in dag.sub_questions if sq.id not in has_dependents]

    # Fallback: if somehow every node is a dependency of another (cycle-free
    # but fully connected), treat all nodes as leaves.
    if not leaves:
        leaves = [sq.id for sq in dag.sub_questions]

    return leaves


# ─── Overall Confidence ──────────────────────────────────────────────────────


def _compute_overall_confidence(
    per_step_confidence: dict[str, float],
    leaf_ids: list[str],
) -> float:
    """
    Compute overall confidence as a weighted average of leaf-node scores.

    All leaf nodes are weighted equally. If no leaf scores are available,
    falls back to the average of all propagated scores.

    Args:
        per_step_confidence: Mapping of sub-question ID to propagated score.
        leaf_ids: IDs of leaf nodes in the DAG.

    Returns:
        A float in [0.0, 1.0] representing overall confidence.
    """
    if not per_step_confidence:
        return 0.0

    leaf_scores = [
        per_step_confidence[lid]
        for lid in leaf_ids
        if lid in per_step_confidence
    ]

    if leaf_scores:
        return sum(leaf_scores) / len(leaf_scores)

    # Fallback: average all node scores
    all_scores = list(per_step_confidence.values())
    return sum(all_scores) / len(all_scores)


# ─── Weakest Links ───────────────────────────────────────────────────────────


def _find_weakest_links(per_step_confidence: dict[str, float]) -> list[str]:
    """
    Find the bottom 20% of nodes by propagated confidence (minimum 1).

    Args:
        per_step_confidence: Mapping of sub-question ID to propagated score.

    Returns:
        List of sub-question IDs sorted by ascending propagated confidence.
    """
    if not per_step_confidence:
        return []

    sorted_nodes = sorted(per_step_confidence.items(), key=lambda item: item[1])
    count = max(1, math.ceil(len(sorted_nodes) * 0.2))
    return [node_id for node_id, _score in sorted_nodes[:count]]


# ─── Uncertainty Classification ──────────────────────────────────────────────


def _classify_uncertainty(
    trace: ReasoningTrace,
    dag: ReasoningDAG,
    per_step_confidence: dict[str, float],
) -> list[UncertaintyFlag]:
    """
    Generate typed uncertainty flags for low-confidence reasoning steps.

    Classification rules:
        - FACTUAL sub-questions → EPISTEMIC ("Could be resolved with more data")
        - SPECULATIVE sub-questions → ALEATORIC ("Inherently uncertain")
        - ANALYTICAL sub-questions → EPISTEMIC ("More analysis could help")

    Only steps at LOW or UNCERTAIN confidence generate flags.

    Args:
        trace: The reasoning trace.
        dag: The reasoning DAG (for sub-question type lookup).
        per_step_confidence: Propagated confidence per node.

    Returns:
        List of UncertaintyFlag instances.
    """
    flags: list[UncertaintyFlag] = []
    sq_map: dict[str, SubQuestion] = {sq.id: sq for sq in dag.sub_questions}

    low_confidence_levels = {ConfidenceLevel.LOW, ConfidenceLevel.UNCERTAIN}

    for step in trace.steps:
        if step.confidence not in low_confidence_levels:
            continue

        sq = sq_map.get(step.sub_question_id)
        if sq is None:
            continue

        propagated_score = per_step_confidence.get(
            step.sub_question_id, step.confidence.score
        )
        severity = 1.0 - propagated_score

        uncertainty_type, reason = _classify_by_question_type(sq.type)
        confidence_label = step.confidence.value

        message = (
            f'This answer depends heavily on "{sq.text}" '
            f"which has {confidence_label} confidence. {reason}"
        )

        flags.append(
            UncertaintyFlag(
                message=message,
                type=uncertainty_type,
                related_sub_question_ids=[step.sub_question_id],
                severity=severity,
            )
        )

    return flags


def _classify_by_question_type(
    sq_type: SubQuestionType,
) -> tuple[UncertaintyType, str]:
    """
    Map a sub-question type to an uncertainty type and explanation.

    Args:
        sq_type: The sub-question's classification.

    Returns:
        Tuple of (UncertaintyType, human-readable reason).
    """
    mapping: dict[SubQuestionType, tuple[UncertaintyType, str]] = {
        SubQuestionType.FACTUAL: (
            UncertaintyType.EPISTEMIC,
            "Could be resolved with more data.",
        ),
        SubQuestionType.SPECULATIVE: (
            UncertaintyType.ALEATORIC,
            "Inherently uncertain.",
        ),
        SubQuestionType.ANALYTICAL: (
            UncertaintyType.EPISTEMIC,
            "More analysis could help.",
        ),
    }
    return mapping[sq_type]


# ─── Conflict Detection ─────────────────────────────────────────────────────


def _detect_conflict_flags(
    trace: ReasoningTrace,
    per_step_confidence: dict[str, float],
) -> list[UncertaintyFlag]:
    """
    Generate flags for reasoning steps that contain evidence conflicts,
    regardless of their confidence level.

    Even HIGH-confidence steps deserve a flag if they note contradictory
    evidence — the user should know that the answer chose one interpretation
    over another.

    Args:
        trace: The reasoning trace.
        per_step_confidence: Propagated confidence per node.

    Returns:
        List of UncertaintyFlag instances for conflict-bearing steps.
    """
    flags: list[UncertaintyFlag] = []

    for step in trace.steps:
        if not step.conflicts:
            continue

        propagated_score = per_step_confidence.get(
            step.sub_question_id, step.confidence.score
        )
        severity = min(1.0, (1.0 - propagated_score) + 0.1 * len(step.conflicts))
        # Cap severity at 1.0
        severity = min(severity, 1.0)

        conflict_summary = "; ".join(step.conflicts[:3])
        suffix = "" if len(step.conflicts) <= 3 else f" (and {len(step.conflicts) - 3} more)"

        message = (
            f'Evidence conflicts detected for "{step.sub_question_text}": '
            f"{conflict_summary}{suffix}"
        )

        flags.append(
            UncertaintyFlag(
                message=message,
                type=UncertaintyType.EPISTEMIC,
                related_sub_question_ids=[step.sub_question_id],
                severity=severity,
            )
        )

    return flags
