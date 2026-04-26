"""Tests for base LLM client functionality."""

import unittest
import warnings
from unittest.mock import MagicMock

import pytest

from tradingagents.llm_clients.base_client import BaseLLMClient, normalize_content


class ConcreteLLMClient(BaseLLMClient):
    """Concrete implementation of BaseLLMClient for testing."""

    def __init__(self, provider: str, model: str, valid: bool = True, **kwargs):
        self.provider = provider
        super().__init__(model, **kwargs)

    def get_llm(self):
        return object()

    def validate_model(self) -> bool:
        return self.model.startswith("valid-")


@pytest.mark.unit
class TestBaseLLMClient(unittest.TestCase):
    """Test BaseLLMClient base class functionality."""

    def test_init_stores_model(self):
        """BaseLLMClient should store the model."""
        client = ConcreteLLMClient("test", "test-model")
        self.assertEqual(client.model, "test-model")

    def test_init_stores_base_url(self):
        """BaseLLMClient should store the optional base_url."""
        client = ConcreteLLMClient("test", "test-model", base_url="https://api.example.com")
        self.assertEqual(client.base_url, "https://api.example.com")

    def test_init_base_url_none(self):
        """BaseLLMClient should accept None as base_url."""
        client = ConcreteLLMClient("test", "test-model", base_url=None)
        self.assertIsNone(client.base_url)

    def test_init_stores_kwargs(self):
        """BaseLLMClient should store additional kwargs."""
        client = ConcreteLLMClient("test", "test-model", timeout=30, max_retries=3)
        self.assertEqual(client.kwargs, {"timeout": 30, "max_retries": 3})

    def test_get_provider_name_from_attribute(self):
        """get_provider_name should return provider attribute if set."""
        client = ConcreteLLMClient("test", "test-model")
        client.provider = "custom-provider"
        self.assertEqual(client.get_provider_name(), "custom-provider")

    def test_get_provider_name_from_class_name(self):
        """get_provider_name should derive from class name if no provider attribute."""
        client = ConcreteLLMClient("test", "test-model")
        # Remove the provider attribute to test class name derivation
        del client.provider
        self.assertEqual(client.get_provider_name(), "concretellm")

    def test_warn_if_unknown_model_no_warning_for_valid(self):
        """No warning should be emitted for valid model."""
        client = ConcreteLLMClient("test", "valid-model")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.warn_if_unknown_model()
        self.assertEqual(len(caught), 0)

    def test_warn_if_unknown_model_emits_warning(self):
        """Warning should be emitted for invalid model."""
        client = ConcreteLLMClient("test", "invalid-model")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.warn_if_unknown_model()
        self.assertEqual(len(caught), 1)
        self.assertIn("invalid-model", str(caught[0].message))
        self.assertIn("test", str(caught[0].message))

    def test_warn_if_unknown_model_custom_provider(self):
        """Warning should use custom provider name when set."""
        client = ConcreteLLMClient("test", "invalid-model")
        client.provider = "my-provider"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.warn_if_unknown_model()
        self.assertEqual(len(caught), 1)
        self.assertIn("my-provider", str(caught[0].message))

    def test_warn_if_unknown_model_runtime_warning_category(self):
        """Warning category should be RuntimeWarning."""
        client = ConcreteLLMClient("test", "invalid-model")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.warn_if_unknown_model()
        self.assertEqual(caught[0].category, RuntimeWarning)


@pytest.mark.unit
class TestNormalizeContent(unittest.TestCase):
    """Test normalize_content function."""

    def test_string_content_unchanged(self):
        """String content should remain unchanged."""
        mock_response = MagicMock()
        mock_response.content = "simple string response"
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "simple string response")
        self.assertIs(result, mock_response)

    def test_list_content_with_text_blocks(self):
        """List content with text blocks should be joined."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "World"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "Hello\nWorld")

    def test_list_content_with_reasoning_and_text(self):
        """Content with reasoning and text blocks should extract only text."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "reasoning", "reasoning_content": "I need to think..."},
            {"type": "text", "text": "Final answer"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "Final answer")

    def test_list_content_with_mixed_types(self):
        """Content with mixed block types should extract strings."""
        mock_response = MagicMock()
        mock_response.content = [
            "plain string",
            {"type": "text", "text": "structured text"},
            {"type": "unknown", "data": "value"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "plain string\nstructured text")

    def test_list_content_empty_text_filtered(self):
        """Empty text blocks should be filtered out."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": ""},
            {"type": "text", "text": "World"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "Hello\nWorld")

    def test_list_content_all_empty(self):
        """Content with only empty text should result in empty string."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "text", "text": ""},
            {"type": "text", "text": ""},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "")

    def test_list_content_non_dict_items(self):
        """Non-dict items in list should be included as-is if string."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "text", "text": "First"},
            "standalone string",
            {"type": "text", "text": "Last"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "First\nstandalone string\nLast")

    def test_list_content_non_dict_non_string_filtered(self):
        """Non-dict non-string items should be filtered out."""
        mock_response = MagicMock()
        mock_response.content = [
            {"type": "text", "text": "First"},
            123,
            {"type": "text", "text": "Last"},
        ]
        result = normalize_content(mock_response)
        self.assertEqual(result.content, "First\nLast")

    def test_dict_content_with_text_key(self):
        """Dict with 'text' key but wrong type should be returned as-is."""
        mock_response = MagicMock()
        mock_response.content = {"type": "other", "text": "should not extract"}
        result = normalize_content(mock_response)
        self.assertEqual(result.content, {"type": "other", "text": "should not extract"})

    def test_none_content(self):
        """None content should remain None."""
        mock_response = MagicMock()
        mock_response.content = None
        result = normalize_content(mock_response)
        self.assertIsNone(result.content)


if __name__ == "__main__":
    unittest.main()
