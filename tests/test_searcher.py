"""Tests for the evidence searcher using mocked HTTP and LLM responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from reasoning_engine.models import (
    ConfidenceLevel,
    EvidencePackage,
    ReasoningDAG,
    SubQuestion,
    SubQuestionType,
)
from reasoning_engine.provider import LLMProvider


class MockProvider(LLMProvider):
    """Mock LLM provider for searcher tests."""

    name = "mock"
    model = "mock-1.0"

    def __init__(self, responses: list[str | dict] | None = None):
        self._responses = responses or []
        self._call_count = 0

    async def complete(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
            self._call_count += 1
            return json.dumps(resp) if isinstance(resp, dict) else resp
        self._call_count += 1
        return "{}"

    async def stream(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> AsyncIterator[str]:
        yield await self.complete(system=system, prompt=prompt, temperature=temperature, max_tokens=max_tokens)


class TestSearcher:
    @pytest.mark.asyncio
    async def test_no_live_data_needed(self):
        """Sub-questions not requiring live data should return empty evidence."""
        from reasoning_engine.searcher import gather_all_evidence

        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="What is 2+2?", type=SubQuestionType.FACTUAL, requires_live_data=False),
            ],
        )

        provider = MockProvider()
        result = await gather_all_evidence(dag, provider)

        assert "sq_1" in result
        assert result["sq_1"].search_failed is False
        assert len(result["sq_1"].evidences) == 0

    @pytest.mark.asyncio
    async def test_evidence_package_structure(self):
        """Evidence packages should have the correct structure."""
        pkg = EvidencePackage(
            sub_question_id="sq_1",
            search_queries=["query 1", "query 2", "query 3"],
            evidences=[],
        )
        assert pkg.sub_question_id == "sq_1"
        assert len(pkg.search_queries) == 3

    @pytest.mark.asyncio
    async def test_gather_calls_callback(self):
        """gather_all_evidence should call on_evidence for each sub-question."""
        from reasoning_engine.searcher import gather_all_evidence

        dag = ReasoningDAG(
            question="Test?",
            sub_questions=[
                SubQuestion(id="sq_1", text="A?", type=SubQuestionType.FACTUAL, requires_live_data=False),
                SubQuestion(id="sq_2", text="B?", type=SubQuestionType.FACTUAL, requires_live_data=False),
            ],
        )

        provider = MockProvider()
        callback_calls = []

        async def on_evidence(sq_id: str, pkg: EvidencePackage) -> None:
            callback_calls.append(sq_id)

        await gather_all_evidence(dag, provider, on_evidence=on_evidence)
        assert len(callback_calls) == 2
