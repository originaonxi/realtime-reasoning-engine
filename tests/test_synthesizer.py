"""Tests for the answer synthesizer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    Evidence,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SearchResult,
    SubQuestion,
    SubQuestionType,
    UncertaintyAnalysis,
    UncertaintyFlag,
    UncertaintyType,
)
from reasoning_engine.provider import LLMProvider


class MockProvider(LLMProvider):
    name = "mock"
    model = "mock-1.0"

    def __init__(self, response: dict):
        self._response = response

    async def complete(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
        return json.dumps(self._response)

    async def stream(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> AsyncIterator[str]:
        yield json.dumps(self._response)


class TestSynthesizer:
    @pytest.mark.asyncio
    async def test_basic_synthesis(self):
        from reasoning_engine.synthesizer import synthesize

        dag = ReasoningDAG(
            question="What is AI?",
            sub_questions=[
                SubQuestion(id="sq_1", text="Define AI", type=SubQuestionType.FACTUAL),
            ],
        )

        trace = ReasoningTrace(steps=[
            ReasoningStep(
                sub_question_id="sq_1",
                sub_question_text="Define AI",
                known_facts=["AI is artificial intelligence"],
                supporting_evidence=["Wikipedia: AI definition"],
                confidence=ConfidenceLevel.HIGH,
                reasoning="Well established definition.",
            ),
        ])

        uncertainty = UncertaintyAnalysis(
            overall_confidence=0.9,
            per_step_confidence={"sq_1": 0.9},
            weakest_links=["sq_1"],
            flags=[],
        )

        evidence = {
            "sq_1": EvidencePackage(
                sub_question_id="sq_1",
                search_queries=["define AI"],
                evidences=[
                    Evidence(
                        claim="AI is artificial intelligence",
                        source=SearchResult(
                            url="https://en.wikipedia.org/wiki/AI",
                            title="Artificial Intelligence - Wikipedia",
                            snippet="AI is...",
                            relevance_score=0.9,
                            recency_score=0.5,
                        ),
                        confidence=ConfidenceLevel.HIGH,
                    ),
                ],
            ),
        }

        provider = MockProvider({
            "answer_text": "Artificial Intelligence (AI) is a field of computer science [1].",
            "key_uncertainties": ["Definition scope varies by context"],
        })

        result = await synthesize("What is AI?", dag, trace, uncertainty, evidence, provider)

        assert result.question == "What is AI?"
        assert "[1]" in result.answer_text
        assert result.confidence_badge == ConfidenceBadge.VERIFIED
        assert len(result.citations) > 0
        assert len(result.key_uncertainties) > 0

    @pytest.mark.asyncio
    async def test_low_confidence_badge(self):
        from reasoning_engine.synthesizer import synthesize

        dag = ReasoningDAG(
            question="Will X happen?",
            sub_questions=[
                SubQuestion(id="sq_1", text="Predict X", type=SubQuestionType.SPECULATIVE),
            ],
        )

        trace = ReasoningTrace(steps=[
            ReasoningStep(
                sub_question_id="sq_1",
                sub_question_text="Predict X",
                known_facts=[],
                supporting_evidence=[],
                confidence=ConfidenceLevel.UNCERTAIN,
                reasoning="Highly speculative.",
            ),
        ])

        uncertainty = UncertaintyAnalysis(
            overall_confidence=0.2,
            per_step_confidence={"sq_1": 0.2},
            weakest_links=["sq_1"],
            flags=[UncertaintyFlag(
                message="Highly uncertain",
                type=UncertaintyType.ALEATORIC,
                related_sub_question_ids=["sq_1"],
                severity=0.8,
            )],
        )

        evidence = {"sq_1": EvidencePackage(sub_question_id="sq_1", search_queries=[], evidences=[])}

        provider = MockProvider({
            "answer_text": "It is impossible to predict with certainty.",
            "key_uncertainties": ["Fundamentally unknowable"],
        })

        result = await synthesize("Will X happen?", dag, trace, uncertainty, evidence, provider)
        assert result.confidence_badge == ConfidenceBadge.SPECULATIVE
