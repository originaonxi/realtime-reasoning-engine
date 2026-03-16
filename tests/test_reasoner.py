"""Tests for the step-by-step reasoner."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from reasoning_engine.models import (
    ConfidenceLevel,
    Evidence,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    SearchResult,
    SubQuestion,
    SubQuestionType,
)
from reasoning_engine.provider import LLMProvider


class MockProvider(LLMProvider):
    """Mock provider that returns structured reasoning responses."""

    name = "mock"
    model = "mock-1.0"

    def __init__(self, responses: list[dict] | None = None):
        self._responses = responses or []
        self._call_count = 0

    async def complete(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
            self._call_count += 1
            return json.dumps(resp)
        self._call_count += 1
        return json.dumps({
            "known_facts": ["Default fact"],
            "supporting_evidence": ["Default evidence"],
            "confidence": "medium",
            "conflicts": [],
            "unverifiable": [],
            "reasoning": "Default reasoning.",
        })

    async def stream(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> AsyncIterator[str]:
        yield await self.complete(system=system, prompt=prompt, temperature=temperature, max_tokens=max_tokens)


class TestReasoner:
    @pytest.mark.asyncio
    async def test_basic_reasoning(self):
        from reasoning_engine.reasoner import reason

        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="What is A?", type=SubQuestionType.FACTUAL),
            ],
        )

        evidence = {
            "sq_1": EvidencePackage(
                sub_question_id="sq_1",
                search_queries=["query"],
                evidences=[],
            ),
        }

        provider = MockProvider([
            {
                "known_facts": ["A is true"],
                "supporting_evidence": ["Source says A is true"],
                "confidence": "high",
                "conflicts": [],
                "unverifiable": [],
                "reasoning": "Based on the evidence, A is true.",
            }
        ])

        trace = await reason(dag, evidence, provider)
        assert len(trace.steps) == 1
        assert trace.steps[0].confidence == ConfidenceLevel.HIGH
        assert "A is true" in trace.steps[0].known_facts

    @pytest.mark.asyncio
    async def test_respects_topological_order(self):
        from reasoning_engine.reasoner import reason

        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
                SubQuestion(id="sq_2", text="B?", type=SubQuestionType.ANALYTICAL, dependencies=["sq_1"]),
            ],
        )

        evidence = {
            "sq_1": EvidencePackage(sub_question_id="sq_1", search_queries=[], evidences=[]),
            "sq_2": EvidencePackage(sub_question_id="sq_2", search_queries=[], evidences=[]),
        }

        provider = MockProvider()
        trace = await reason(dag, evidence, provider)

        assert len(trace.steps) == 2
        assert trace.steps[0].sub_question_id == "sq_1"
        assert trace.steps[1].sub_question_id == "sq_2"

    @pytest.mark.asyncio
    async def test_callback_invoked(self):
        from reasoning_engine.reasoner import reason

        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL),
            ],
        )

        evidence = {
            "sq_1": EvidencePackage(sub_question_id="sq_1", search_queries=[], evidences=[]),
        }

        steps_received: list[ReasoningStep] = []

        async def on_step(step: ReasoningStep) -> None:
            steps_received.append(step)

        provider = MockProvider()
        await reason(dag, evidence, provider, on_step=on_step)
        assert len(steps_received) == 1
