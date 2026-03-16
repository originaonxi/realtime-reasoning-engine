"""Tests for the question decomposer using a mock provider."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from reasoning_engine.models import SubQuestionType
from reasoning_engine.provider import LLMProvider


class MockProvider(LLMProvider):
    """Mock LLM provider that returns pre-configured responses."""

    name = "mock"
    model = "mock-1.0"

    def __init__(self, response: str | dict):
        self._response = json.dumps(response) if isinstance(response, dict) else response

    async def complete(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
        return self._response

    async def stream(self, *, system: str, prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> AsyncIterator[str]:
        yield self._response


class TestDecomposer:
    @pytest.mark.asyncio
    async def test_basic_decomposition(self):
        from reasoning_engine.decomposer import decompose

        mock_response = {
            "sub_questions": [
                {
                    "id": "sq_1",
                    "text": "What chips are used in AI?",
                    "type": "factual",
                    "dependencies": [],
                    "requires_live_data": True,
                },
                {
                    "id": "sq_2",
                    "text": "Where are these chips made?",
                    "type": "factual",
                    "dependencies": ["sq_1"],
                    "requires_live_data": True,
                },
                {
                    "id": "sq_3",
                    "text": "What are the geopolitical risks?",
                    "type": "analytical",
                    "dependencies": ["sq_1", "sq_2"],
                    "requires_live_data": True,
                },
            ]
        }

        provider = MockProvider(mock_response)
        dag = await decompose("What are the risks to AI chip supply chains?", provider)

        assert len(dag.sub_questions) == 3
        assert dag.sub_questions[0].type == SubQuestionType.FACTUAL
        assert dag.sub_questions[2].type == SubQuestionType.ANALYTICAL
        assert "sq_1" in dag.sub_questions[2].dependencies

    @pytest.mark.asyncio
    async def test_dag_is_valid(self):
        """Decomposition should produce a valid acyclic graph."""
        from reasoning_engine.decomposer import decompose

        mock_response = {
            "sub_questions": [
                {"id": "sq_1", "text": "A?", "type": "factual", "dependencies": [], "requires_live_data": False},
                {"id": "sq_2", "text": "B?", "type": "analytical", "dependencies": ["sq_1"], "requires_live_data": False},
            ]
        }

        provider = MockProvider(mock_response)
        dag = await decompose("Test question", provider)

        order = dag.topological_order()
        ids = [sq.id for sq in order]
        assert ids.index("sq_1") < ids.index("sq_2")

    @pytest.mark.asyncio
    async def test_single_question_decomposition(self):
        """Simple questions might decompose into a single node."""
        from reasoning_engine.decomposer import decompose

        mock_response = {
            "sub_questions": [
                {"id": "sq_1", "text": "What is 2+2?", "type": "factual", "dependencies": [], "requires_live_data": False},
            ]
        }

        provider = MockProvider(mock_response)
        dag = await decompose("What is 2+2?", provider)
        assert len(dag.sub_questions) == 1
