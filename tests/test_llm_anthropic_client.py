"""Tests for Anthropic LLM client."""

import unittest
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.llm_clients.anthropic_client import AnthropicClient, NormalizedChatAnthropic


@pytest.mark.unit
class TestAnthropicClient(unittest.TestCase):
    """Test AnthropicClient functionality."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.anthropic_client.NormalizedChatAnthropic"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_init_stores_model(self):
        """AnthropicClient should store the model."""
        client = AnthropicClient("claude-sonnet-4-6")
        self.assertEqual(client.model, "claude-sonnet-4-6")

    def test_init_stores_base_url(self):
        """AnthropicClient should store the optional base_url."""
        client = AnthropicClient("claude-sonnet-4-6", base_url="https://custom.anthropic.api")
        self.assertEqual(client.base_url, "https://custom.anthropic.api")

    def test_init_stores_kwargs(self):
        """AnthropicClient should store additional kwargs."""
        client = AnthropicClient("claude-sonnet-4-6", timeout=30, max_retries=3)
        self.assertEqual(client.kwargs, {"timeout": 30, "max_retries": 3})

    def test_get_llm_returns_configured_instance(self):
        """get_llm should return NormalizedChatAnthropic instance."""
        client = AnthropicClient("claude-sonnet-4-6", api_key="test-key")
        result = client.get_llm()
        self.mock_llm_class.assert_called_once()
        self.assertIsInstance(result, MagicMock)

    def test_get_llm_passes_model_name(self):
        """get_llm should pass model name to the LLM."""
        client = AnthropicClient("claude-opus-4-6", api_key="test-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["model"], "claude-opus-4-6")

    def test_get_llm_with_base_url(self):
        """get_llm should pass base_url when provided."""
        client = AnthropicClient(
            "claude-sonnet-4-6",
            base_url="https://custom.anthropic.api/v1",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://custom.anthropic.api/v1")

    def test_get_llm_without_base_url(self):
        """get_llm should not pass base_url when not provided."""
        client = AnthropicClient("claude-sonnet-4-6", api_key="test-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertNotIn("base_url", call_kwargs)

    def test_get_llm_passes_timeout(self):
        """get_llm should pass timeout to the LLM."""
        client = AnthropicClient("claude-sonnet-4-6", timeout=60)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["timeout"], 60)

    def test_get_llm_passes_max_retries(self):
        """get_llm should pass max_retries to the LLM."""
        client = AnthropicClient("claude-sonnet-4-6", max_retries=5)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["max_retries"], 5)

    def test_get_llm_passes_api_key(self):
        """get_llm should pass api_key to the LLM."""
        client = AnthropicClient("claude-sonnet-4-6", api_key="sk-ant-api03-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["api_key"], "sk-ant-api03-key")

    def test_get_llm_passes_max_tokens(self):
        """get_llm should pass max_tokens to the LLM."""
        client = AnthropicClient("claude-sonnet-4-6", max_tokens=4096)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["max_tokens"], 4096)

    def test_get_llm_passes_callbacks(self):
        """get_llm should pass callbacks to the LLM."""
        callbacks = MagicMock()
        client = AnthropicClient("claude-sonnet-4-6", callbacks=callbacks)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["callbacks"], callbacks)

    def test_get_llm_passes_effort(self):
        """get_llm should pass effort to the LLM."""
        client = AnthropicClient("claude-sonnet-4-6", effort="medium")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["effort"], "medium")

    def test_get_llm_passes_http_client(self):
        """get_llm should pass http_client to the LLM."""
        http_client = MagicMock()
        client = AnthropicClient("claude-sonnet-4-6", http_client=http_client)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["http_client"], http_client)

    def test_get_llm_passes_http_async_client(self):
        """get_llm should pass http_async_client to the LLM."""
        http_async_client = MagicMock()
        client = AnthropicClient("claude-sonnet-4-6", http_async_client=http_async_client)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["http_async_client"], http_async_client)

    def test_get_llm_warns_for_unknown_model(self):
        """get_llm should warn when model is not in known list."""
        client = AnthropicClient("unknown-claude-model", api_key="test-key")
        with self.assertWarns(RuntimeWarning) as cm:
            client.get_llm()
        self.assertIn("unknown-claude-model", str(cm.warning))


@pytest.mark.unit
class TestNormalizedChatAnthropic(unittest.TestCase):
    """Test NormalizedChatAnthropic normalization."""

    def test_invoke_normalizes_content(self):
        """invoke should call normalize_content on result."""
        with patch(
            "tradingagents.llm_clients.anthropic_client.ChatAnthropic.invoke",
            return_value=MagicMock(content="raw response")
        ) as mock_super:
            llm = NormalizedChatAnthropic(model="test")
            result = llm.invoke("test input")

            mock_super.assert_called_once_with("test input", None)
            self.assertEqual(result.content, "raw response")


if __name__ == "__main__":
    unittest.main()
