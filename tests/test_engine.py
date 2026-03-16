"""Tests for the engine orchestrator using mocked stages."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SubQuestion,
    SubQuestionType,
    SynthesizedAnswer,
    UncertaintyAnalysis,
)
from reasoning_engine.engine import NoOpCallbacks, ReasoningEngine
from reasoning_engine.provider import LLMProvider


class MockProvider(LLMProvider):
    name = "mock"
    model = "mock-1.0"

    async def complete(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
        return "{}"

    async def stream(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> AsyncIterator[str]:
        yield "{}"


class TestNoOpCallbacks:
    @pytest.mark.asyncio
    async def test_all_callbacks_are_callable(self):
        cb = NoOpCallbacks()
        await cb.on_stage_start("test", "msg")
        await cb.on_stage_complete("test", None)
        await cb.on_decomposition(ReasoningDAG(
            question="Test?",
            sub_questions=[SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL)],
        ))
        await cb.on_evidence("sq_1", EvidencePackage(sub_question_id="sq_1", search_queries=[]))
        await cb.on_reasoning_step(ReasoningStep(
            sub_question_id="sq_1",
            sub_question_text="A?",
            known_facts=[],
            supporting_evidence=[],
            confidence=ConfidenceLevel.HIGH,
            reasoning="test",
        ))
        await cb.on_uncertainty(UncertaintyAnalysis(
            overall_confidence=0.9,
            per_step_confidence={},
            weakest_links=[],
        ))
        await cb.on_error("test", "error")


class TestReasoningEngine:
    @pytest.mark.asyncio
    async def test_engine_orchestration(self):
        """Test that the engine calls all 5 stages in order."""
        mock_dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            ],
        )

        mock_evidence = {
            "sq_1": EvidencePackage(sub_question_id="sq_1", search_queries=[], evidences=[]),
        }

        mock_trace = ReasoningTrace(steps=[
            ReasoningStep(
                sub_question_id="sq_1",
                sub_question_text="A?",
                known_facts=["fact"],
                supporting_evidence=["ev"],
                confidence=ConfidenceLevel.HIGH,
                reasoning="reasoning",
            ),
        ])

        mock_uncertainty = UncertaintyAnalysis(
            overall_confidence=0.9,
            per_step_confidence={"sq_1": 0.9},
            weakest_links=["sq_1"],
        )

        mock_answer = SynthesizedAnswer(
            question="Test?",
            answer_text="Answer",
            confidence_badge=ConfidenceBadge.VERIFIED,
            citations=[],
            key_uncertainties=[],
            reasoning_dag=mock_dag,
            reasoning_trace=mock_trace,
            uncertainty_analysis=mock_uncertainty,
        )

        with (
            patch("reasoning_engine.decomposer.decompose", new_callable=AsyncMock, return_value=mock_dag),
            patch("reasoning_engine.searcher.gather_all_evidence", new_callable=AsyncMock, return_value=mock_evidence),
            patch("reasoning_engine.reasoner.reason", new_callable=AsyncMock, return_value=mock_trace),
            patch("reasoning_engine.uncertainty.analyze_uncertainty", return_value=mock_uncertainty),
            patch("reasoning_engine.synthesizer.synthesize", new_callable=AsyncMock, return_value=mock_answer),
        ):
            engine = ReasoningEngine(provider=MockProvider())
            result = await engine.reason("Test?")

            assert result.question == "Test?"
            assert result.confidence_badge == ConfidenceBadge.VERIFIED
            assert "provider" in result.metadata
            assert "total_time_seconds" in result.metadata
