"""Tests for uncertainty quantification — the only LLM-free stage."""

from __future__ import annotations

import pytest

from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SubQuestion,
    SubQuestionType,
    UncertaintyType,
)
from reasoning_engine.uncertainty import analyze_uncertainty


def _make_step(sq_id: str, text: str, confidence: ConfidenceLevel) -> ReasoningStep:
    """Helper to create a reasoning step."""
    return ReasoningStep(
        sub_question_id=sq_id,
        sub_question_text=text,
        known_facts=["fact"],
        supporting_evidence=["evidence"],
        confidence=confidence,
        reasoning="reasoning",
    )


def _make_dag(sub_questions: list[SubQuestion]) -> ReasoningDAG:
    return ReasoningDAG(question="Test?", sub_questions=sub_questions)


class TestBasicUncertainty:
    def test_empty_trace(self):
        dag = _make_dag([SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL)])
        trace = ReasoningTrace(steps=[])
        result = analyze_uncertainty(trace, dag)
        assert result.overall_confidence == 0.0

    def test_single_high_confidence(self):
        dag = _make_dag([SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL)])
        trace = ReasoningTrace(steps=[_make_step("sq_1", "A?", ConfidenceLevel.HIGH)])
        result = analyze_uncertainty(trace, dag)
        assert result.overall_confidence == 0.9
        assert result.confidence_badge == ConfidenceBadge.VERIFIED

    def test_single_low_confidence(self):
        dag = _make_dag([SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL)])
        trace = ReasoningTrace(steps=[_make_step("sq_1", "A?", ConfidenceLevel.LOW)])
        result = analyze_uncertainty(trace, dag)
        assert result.overall_confidence == 0.4
        assert result.confidence_badge == ConfidenceBadge.UNCERTAIN


class TestConfidencePropagation:
    def test_dependency_limits_confidence(self):
        """Parent confidence should be min(own, min(deps))."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            SubQuestion(id="sq_2", text="B?", type=SubQuestionType.ANALYTICAL, dependencies=["sq_1"]),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.LOW),  # 0.4
            _make_step("sq_2", "B?", ConfidenceLevel.HIGH),  # 0.9, but dep is 0.4
        ])
        result = analyze_uncertainty(trace, dag)
        # sq_2's propagated confidence should be min(0.9, 0.4) = 0.4
        assert result.per_step_confidence["sq_2"] == pytest.approx(0.4)

    def test_diamond_propagation(self):
        """Diamond: A→B, A→C, B→D, C→D. LOW A should cascade."""
        dag = _make_dag([
            SubQuestion(id="a", text="A?", type=SubQuestionType.FACTUAL),
            SubQuestion(id="b", text="B?", type=SubQuestionType.FACTUAL, dependencies=["a"]),
            SubQuestion(id="c", text="C?", type=SubQuestionType.FACTUAL, dependencies=["a"]),
            SubQuestion(id="d", text="D?", type=SubQuestionType.ANALYTICAL, dependencies=["b", "c"]),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("a", "A?", ConfidenceLevel.LOW),      # 0.4
            _make_step("b", "B?", ConfidenceLevel.HIGH),      # min(0.9, 0.4) = 0.4
            _make_step("c", "C?", ConfidenceLevel.HIGH),      # min(0.9, 0.4) = 0.4
            _make_step("d", "D?", ConfidenceLevel.HIGH),      # min(0.9, 0.4, 0.4) = 0.4
        ])
        result = analyze_uncertainty(trace, dag)
        assert result.per_step_confidence["d"] == pytest.approx(0.4)

    def test_independent_nodes_averaged(self):
        """Two independent nodes should be averaged for overall."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            SubQuestion(id="sq_2", text="B?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.HIGH),   # 0.9
            _make_step("sq_2", "B?", ConfidenceLevel.LOW),    # 0.4
        ])
        result = analyze_uncertainty(trace, dag)
        # Both are leaves (no dependents in this simple case)
        assert result.overall_confidence == pytest.approx(0.65)


class TestWeakestLinks:
    def test_identifies_weakest(self):
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            SubQuestion(id="sq_2", text="B?", type=SubQuestionType.FACTUAL),
            SubQuestion(id="sq_3", text="C?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.HIGH),
            _make_step("sq_2", "B?", ConfidenceLevel.UNCERTAIN),
            _make_step("sq_3", "C?", ConfidenceLevel.HIGH),
        ])
        result = analyze_uncertainty(trace, dag)
        assert "sq_2" in result.weakest_links

    def test_minimum_one_weakest_link(self):
        """Even if all HIGH, should still identify at least one weakest."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.HIGH),
        ])
        result = analyze_uncertainty(trace, dag)
        assert len(result.weakest_links) >= 1


class TestUncertaintyFlags:
    def test_epistemic_for_factual(self):
        """FACTUAL questions with low confidence → epistemic uncertainty."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="What is X?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "What is X?", ConfidenceLevel.LOW),
        ])
        result = analyze_uncertainty(trace, dag)
        epistemic_flags = [f for f in result.flags if f.type == UncertaintyType.EPISTEMIC]
        assert len(epistemic_flags) > 0

    def test_aleatoric_for_speculative(self):
        """SPECULATIVE questions → aleatoric uncertainty."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="Will X happen?", type=SubQuestionType.SPECULATIVE),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "Will X happen?", ConfidenceLevel.UNCERTAIN),
        ])
        result = analyze_uncertainty(trace, dag)
        aleatoric_flags = [f for f in result.flags if f.type == UncertaintyType.ALEATORIC]
        assert len(aleatoric_flags) > 0

    def test_no_flags_for_high_confidence(self):
        """HIGH confidence steps should not generate uncertainty flags."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.HIGH),
        ])
        result = analyze_uncertainty(trace, dag)
        assert len(result.flags) == 0

    def test_flag_severity(self):
        """Flag severity should be 1.0 - propagated_confidence."""
        dag = _make_dag([
            SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
        ])
        trace = ReasoningTrace(steps=[
            _make_step("sq_1", "A?", ConfidenceLevel.LOW),  # score = 0.4
        ])
        result = analyze_uncertainty(trace, dag)
        assert len(result.flags) > 0
        assert result.flags[0].severity == pytest.approx(0.6)
