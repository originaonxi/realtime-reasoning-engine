"""Tests for core data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    Evidence,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SearchResult,
    StageEvent,
    SubQuestion,
    SubQuestionType,
    SynthesizedAnswer,
    UncertaintyAnalysis,
    UncertaintyFlag,
    UncertaintyType,
)


# ─── SubQuestion ─────────────────────────────────────────────────────────────


class TestSubQuestion:
    def test_create_minimal(self):
        sq = SubQuestion(id="sq_1", text="What is X?", type=SubQuestionType.FACTUAL)
        assert sq.id == "sq_1"
        assert sq.dependencies == []
        assert sq.requires_live_data is False

    def test_create_with_dependencies(self):
        sq = SubQuestion(
            id="sq_2",
            text="How does X affect Y?",
            type=SubQuestionType.ANALYTICAL,
            dependencies=["sq_1"],
            requires_live_data=True,
        )
        assert sq.dependencies == ["sq_1"]
        assert sq.requires_live_data is True

    def test_all_types(self):
        for t in SubQuestionType:
            sq = SubQuestion(id="test", text="test", type=t)
            assert sq.type == t


# ─── ReasoningDAG ────────────────────────────────────────────────────────────


class TestReasoningDAG:
    def test_simple_dag(self):
        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
                SubQuestion(
                    id="sq_2",
                    text="B?",
                    type=SubQuestionType.ANALYTICAL,
                    dependencies=["sq_1"],
                ),
            ],
        )
        assert len(dag.sub_questions) == 2
        assert dag.edges == [("sq_1", "sq_2")]

    def test_cycle_detection(self):
        with pytest.raises(ValidationError, match="cycle"):
            ReasoningDAG(
                question="Test?",
                sub_questions=[
                    SubQuestion(
                        id="sq_1",
                        text="A?",
                        type=SubQuestionType.FACTUAL,
                        dependencies=["sq_2"],
                    ),
                    SubQuestion(
                        id="sq_2",
                        text="B?",
                        type=SubQuestionType.FACTUAL,
                        dependencies=["sq_1"],
                    ),
                ],
            )

    def test_missing_dependency(self):
        with pytest.raises(ValidationError, match="doesn't exist"):
            ReasoningDAG(
                question="Test?",
                sub_questions=[
                    SubQuestion(
                        id="sq_1",
                        text="A?",
                        type=SubQuestionType.FACTUAL,
                        dependencies=["nonexistent"],
                    ),
                ],
            )

    def test_topological_order(self):
        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_3", text="C?", type=SubQuestionType.FACTUAL, dependencies=["sq_1", "sq_2"]),
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
                SubQuestion(id="sq_2", text="B?", type=SubQuestionType.FACTUAL, dependencies=["sq_1"]),
            ],
        )
        order = dag.topological_order()
        ids = [sq.id for sq in order]
        assert ids.index("sq_1") < ids.index("sq_2")
        assert ids.index("sq_1") < ids.index("sq_3")
        assert ids.index("sq_2") < ids.index("sq_3")

    def test_get_sub_question(self):
        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            ],
        )
        assert dag.get_sub_question("sq_1").text == "A?"
        with pytest.raises(KeyError):
            dag.get_sub_question("nonexistent")

    def test_node_ids(self):
        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
                SubQuestion(id="sq_2", text="B?", type=SubQuestionType.FACTUAL),
            ],
        )
        assert dag.node_ids == {"sq_1", "sq_2"}

    def test_single_node_dag(self):
        dag = ReasoningDAG(
            question="Simple?",
            sub_questions=[
                SubQuestion(id="sq_1", text="Just one?", type=SubQuestionType.FACTUAL),
            ],
        )
        assert len(dag.topological_order()) == 1

    def test_diamond_dag(self):
        """Test diamond dependency: A → B, A → C, B → D, C → D."""
        dag = ReasoningDAG(
            question="Diamond?",
            sub_questions=[
                SubQuestion(id="a", text="A?", type=SubQuestionType.FACTUAL),
                SubQuestion(id="b", text="B?", type=SubQuestionType.FACTUAL, dependencies=["a"]),
                SubQuestion(id="c", text="C?", type=SubQuestionType.FACTUAL, dependencies=["a"]),
                SubQuestion(id="d", text="D?", type=SubQuestionType.ANALYTICAL, dependencies=["b", "c"]),
            ],
        )
        order = [sq.id for sq in dag.topological_order()]
        assert order.index("a") < order.index("b")
        assert order.index("a") < order.index("c")
        assert order.index("b") < order.index("d")
        assert order.index("c") < order.index("d")


# ─── Confidence ──────────────────────────────────────────────────────────────


class TestConfidence:
    def test_confidence_scores(self):
        assert ConfidenceLevel.HIGH.score == 0.9
        assert ConfidenceLevel.MEDIUM.score == 0.7
        assert ConfidenceLevel.LOW.score == 0.4
        assert ConfidenceLevel.UNCERTAIN.score == 0.2

    def test_badge_from_score(self):
        assert ConfidenceBadge.from_score(0.95) == ConfidenceBadge.VERIFIED
        assert ConfidenceBadge.from_score(0.85) == ConfidenceBadge.VERIFIED
        assert ConfidenceBadge.from_score(0.75) == ConfidenceBadge.LIKELY
        assert ConfidenceBadge.from_score(0.65) == ConfidenceBadge.LIKELY
        assert ConfidenceBadge.from_score(0.50) == ConfidenceBadge.UNCERTAIN
        assert ConfidenceBadge.from_score(0.40) == ConfidenceBadge.UNCERTAIN
        assert ConfidenceBadge.from_score(0.30) == ConfidenceBadge.SPECULATIVE
        assert ConfidenceBadge.from_score(0.0) == ConfidenceBadge.SPECULATIVE


# ─── SearchResult & Evidence ────────────────────────────────────────────────


class TestEvidence:
    def test_search_result_validation(self):
        sr = SearchResult(
            url="https://example.com",
            title="Test",
            snippet="Test snippet",
            relevance_score=0.8,
            recency_score=0.5,
        )
        assert sr.relevance_score == 0.8

    def test_search_result_score_bounds(self):
        with pytest.raises(ValidationError):
            SearchResult(
                url="https://example.com",
                title="Test",
                snippet="Test",
                relevance_score=1.5,
                recency_score=0.5,
            )

    def test_evidence_package(self):
        pkg = EvidencePackage(
            sub_question_id="sq_1",
            search_queries=["query 1", "query 2"],
            evidences=[],
        )
        assert pkg.search_failed is False
        assert pkg.failure_reason is None


# ─── ReasoningTrace ─────────────────────────────────────────────────────────


class TestReasoningTrace:
    def test_get_step(self):
        trace = ReasoningTrace(
            steps=[
                ReasoningStep(
                    sub_question_id="sq_1",
                    sub_question_text="Test?",
                    known_facts=["fact1"],
                    supporting_evidence=["ev1"],
                    confidence=ConfidenceLevel.HIGH,
                    reasoning="Because.",
                ),
            ]
        )
        assert trace.get_step("sq_1") is not None
        assert trace.get_step("sq_99") is None


# ─── UncertaintyAnalysis ────────────────────────────────────────────────────


class TestUncertaintyAnalysis:
    def test_confidence_badge_property(self):
        analysis = UncertaintyAnalysis(
            overall_confidence=0.9,
            per_step_confidence={"sq_1": 0.9},
            weakest_links=[],
            flags=[],
        )
        assert analysis.confidence_badge == ConfidenceBadge.VERIFIED

    def test_uncertainty_flag(self):
        flag = UncertaintyFlag(
            message="Depends on X",
            type=UncertaintyType.EPISTEMIC,
            related_sub_question_ids=["sq_1"],
            severity=0.6,
        )
        assert flag.type == UncertaintyType.EPISTEMIC
        assert flag.severity == 0.6


# ─── StageEvent ──────────────────────────────────────────────────────────────


class TestStageEvent:
    def test_create_event(self):
        event = StageEvent(stage="decomposition", status="started")
        assert event.stage == "decomposition"
        assert event.data == {}
