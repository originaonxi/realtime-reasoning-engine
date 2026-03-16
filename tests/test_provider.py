"""Tests for the LLM provider abstraction."""

from __future__ import annotations

import pytest

from reasoning_engine.provider import extract_json, get_provider


class TestExtractJson:
    def test_pure_json(self):
        result = extract_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_with_code_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = extract_json(text)
        assert result == {"key": "value"}

    def test_json_with_plain_code_fence(self):
        text = '```\n{"key": "value"}\n```'
        result = extract_json(text)
        assert result == {"key": "value"}

    def test_json_with_surrounding_text(self):
        text = 'Here is the result:\n{"key": "value"}\nDone.'
        result = extract_json(text)
        assert result == {"key": "value"}

    def test_nested_json(self):
        text = '{"outer": {"inner": [1, 2, 3]}}'
        result = extract_json(text)
        assert result["outer"]["inner"] == [1, 2, 3]

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="Could not extract"):
            extract_json("This is not JSON at all")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            extract_json("")

    def test_json_with_whitespace(self):
        text = '  \n  {"key": "value"}  \n  '
        result = extract_json(text)
        assert result == {"key": "value"}

    def test_complex_nested_json(self):
        text = '''Here's what I found:
```json
{
  "sub_questions": [
    {"id": "sq_1", "text": "What is X?", "type": "factual", "dependencies": [], "requires_live_data": true},
    {"id": "sq_2", "text": "How does X relate to Y?", "type": "analytical", "dependencies": ["sq_1"], "requires_live_data": false}
  ]
}
```
That's the decomposition.'''
        result = extract_json(text)
        assert len(result["sub_questions"]) == 2
        assert result["sub_questions"][0]["id"] == "sq_1"


class TestGetProvider:
    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("gemini")

    def test_claude_without_key_raises(self):
        """Claude provider without API key should raise ValueError."""
        import os
        original = os.environ.get("ANTHROPIC_API_KEY")
        try:
            os.environ.pop("ANTHROPIC_API_KEY", None)
            with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
                get_provider("claude")
        finally:
            if original:
                os.environ["ANTHROPIC_API_KEY"] = original

    def test_openai_without_key_raises(self):
        """OpenAI provider without API key should raise ValueError."""
        import os
        original = os.environ.get("OPENAI_API_KEY")
        try:
            os.environ.pop("OPENAI_API_KEY", None)
            with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                get_provider("openai")
        finally:
            if original:
                os.environ["OPENAI_API_KEY"] = original
