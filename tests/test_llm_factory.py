"""Tests for LLM client factory."""

import unittest
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.llm_clients.factory import create_llm_client
from tradingagents.llm_clients.base_client import BaseLLMClient


@pytest.mark.unit
class TestCreateLLMClient(unittest.TestCase):
    """Test create_llm_client factory function."""

    def test_creates_openai_client(self):
        """create_llm_client should create OpenAIClient for 'openai' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("openai", "gpt-5.4-mini")

            mock_class.assert_called_once_with("gpt-5.4-mini", None, provider="openai")
            self.assertEqual(result, mock_instance)

    def test_creates_anthropic_client(self):
        """create_llm_client should create AnthropicClient for 'anthropic' provider."""
        with patch("tradingagents.llm_clients.anthropic_client.AnthropicClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("anthropic", "claude-sonnet-4-6")

            mock_class.assert_called_once_with("claude-sonnet-4-6", None)
            self.assertEqual(result, mock_instance)

    def test_creates_google_client(self):
        """create_llm_client should create GoogleClient for 'google' provider."""
        with patch("tradingagents.llm_clients.google_client.GoogleClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("google", "gemini-2.5-flash")

            mock_class.assert_called_once_with("gemini-2.5-flash", None)
            self.assertEqual(result, mock_instance)

    def test_creates_azure_client(self):
        """create_llm_client should create AzureOpenAIClient for 'azure' provider."""
        with patch("tradingagents.llm_clients.azure_client.AzureOpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("azure", "gpt-4")

            mock_class.assert_called_once_with("gpt-4", None)
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_xai(self):
        """create_llm_client should create OpenAIClient for 'xai' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("xai", "grok-4")

            mock_class.assert_called_once_with("grok-4", None, provider="xai")
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_deepseek(self):
        """create_llm_client should create OpenAIClient for 'deepseek' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("deepseek", "deepseek-chat")

            mock_class.assert_called_once_with("deepseek-chat", None, provider="deepseek")
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_qwen(self):
        """create_llm_client should create OpenAIClient for 'qwen' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("qwen", "qwen3.5-flash")

            mock_class.assert_called_once_with("qwen3.5-flash", None, provider="qwen")
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_glm(self):
        """create_llm_client should create OpenAIClient for 'glm' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("glm", "glm-4.7")

            mock_class.assert_called_once_with("glm-4.7", None, provider="glm")
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_openrouter(self):
        """create_llm_client should create OpenAIClient for 'openrouter' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("openrouter", "anthropic/claude-3-opus")

            mock_class.assert_called_once_with(
                "anthropic/claude-3-opus", None, provider="openrouter"
            )
            self.assertEqual(result, mock_instance)

    def test_creates_openai_client_for_ollama(self):
        """create_llm_client should create OpenAIClient for 'ollama' provider."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            result = create_llm_client("ollama", "qwen3:latest")

            mock_class.assert_called_once_with("qwen3:latest", None, provider="ollama")
            self.assertEqual(result, mock_instance)


@pytest.mark.unit
class TestCreateLLMClientBaseUrl(unittest.TestCase):
    """Test create_llm_client with base_url parameter."""

    def test_passes_base_url_to_openai_client(self):
        """create_llm_client should pass base_url to OpenAIClient."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "openai", "gpt-5.4-mini",
                base_url="https://custom.api/v1"
            )

            mock_class.assert_called_once_with(
                "gpt-5.4-mini", "https://custom.api/v1", provider="openai"
            )

    def test_passes_base_url_to_anthropic_client(self):
        """create_llm_client should pass base_url to AnthropicClient."""
        with patch("tradingagents.llm_clients.anthropic_client.AnthropicClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "anthropic", "claude-sonnet-4-6",
                base_url="https://custom.anthropic.api"
            )

            mock_class.assert_called_once_with(
                "claude-sonnet-4-6", "https://custom.anthropic.api"
            )

    def test_passes_base_url_to_google_client(self):
        """create_llm_client should pass base_url to GoogleClient."""
        with patch("tradingagents.llm_clients.google_client.GoogleClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "google", "gemini-2.5-flash",
                base_url="https://custom.gemini.api"
            )

            mock_class.assert_called_once_with(
                "gemini-2.5-flash", "https://custom.gemini.api"
            )


@pytest.mark.unit
class TestCreateLLMClientKwargs(unittest.TestCase):
    """Test create_llm_client passes kwargs to clients."""

    def test_passes_kwargs_to_openai_client(self):
        """create_llm_client should pass kwargs to OpenAIClient."""
        with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "openai", "gpt-5.4-mini",
                api_key="test-key", timeout=30
            )

            mock_class.assert_called_once()
            _, kwargs = mock_class.call_args
            self.assertEqual(kwargs["api_key"], "test-key")
            self.assertEqual(kwargs["timeout"], 30)

    def test_passes_kwargs_to_anthropic_client(self):
        """create_llm_client should pass kwargs to AnthropicClient."""
        with patch("tradingagents.llm_clients.anthropic_client.AnthropicClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "anthropic", "claude-sonnet-4-6",
                api_key="sk-ant-key", max_tokens=4096
            )

            mock_class.assert_called_once()
            _, kwargs = mock_class.call_args
            self.assertEqual(kwargs["api_key"], "sk-ant-key")
            self.assertEqual(kwargs["max_tokens"], 4096)

    def test_passes_kwargs_to_google_client(self):
        """create_llm_client should pass kwargs to GoogleClient."""
        with patch("tradingagents.llm_clients.google_client.GoogleClient") as mock_class:
            mock_instance = MagicMock(spec=BaseLLMClient)
            mock_class.return_value = mock_instance

            create_llm_client(
                "google", "gemini-2.5-flash",
                api_key="google-key", thinking_level="high"
            )

            mock_class.assert_called_once()
            _, kwargs = mock_class.call_args
            self.assertEqual(kwargs["api_key"], "google-key")
            self.assertEqual(kwargs["thinking_level"], "high")


@pytest.mark.unit
class TestCreateLLMClientProviderCaseInsensitive(unittest.TestCase):
    """Test that provider names are case insensitive."""

    def test_openai_case_insensitive(self):
        """'OPENAI', 'OpenAI', 'openai' should all work."""
        for provider in ["OPENAI", "OpenAI", "openai"]:
            with self.subTest(provider=provider):
                with patch("tradingagents.llm_clients.openai_client.OpenAIClient") as mock_class:
                    mock_instance = MagicMock(spec=BaseLLMClient)
                    mock_class.return_value = mock_instance

                    result = create_llm_client(provider, "gpt-5.4-mini")

                    mock_class.assert_called_once()
                    self.assertEqual(result, mock_instance)

    def test_anthropic_case_insensitive(self):
        """'ANTHROPIC', 'Anthropic', 'anthropic' should all work."""
        for provider in ["ANTHROPIC", "Anthropic", "anthropic"]:
            with self.subTest(provider=provider):
                with patch("tradingagents.llm_clients.anthropic_client.AnthropicClient") as mock_class:
                    mock_instance = MagicMock(spec=BaseLLMClient)
                    mock_class.return_value = mock_instance

                    result = create_llm_client(provider, "claude-sonnet-4-6")

                    mock_class.assert_called_once()
                    self.assertEqual(result, mock_instance)

    def test_google_case_insensitive(self):
        """'GOOGLE', 'Google', 'google' should all work."""
        for provider in ["GOOGLE", "Google", "google"]:
            with self.subTest(provider=provider):
                with patch("tradingagents.llm_clients.google_client.GoogleClient") as mock_class:
                    mock_instance = MagicMock(spec=BaseLLMClient)
                    mock_class.return_value = mock_instance

                    result = create_llm_client(provider, "gemini-2.5-flash")

                    mock_class.assert_called_once()
                    self.assertEqual(result, mock_instance)


@pytest.mark.unit
class TestCreateLLMClientErrors(unittest.TestCase):
    """Test error handling in create_llm_client."""

    def test_unsupported_provider_raises_value_error(self):
        """create_llm_client should raise ValueError for unsupported providers."""
        with pytest.raises(ValueError) as cm:
            create_llm_client("unsupported-provider", "some-model")

        self.assertIn("Unsupported LLM provider", str(cm.value))
        self.assertIn("unsupported-provider", str(cm.value))

    def test_unsupported_provider_error_message(self):
        """Error message should clearly indicate the unsupported provider."""
        with pytest.raises(ValueError) as cm:
            create_llm_client("fake", "some-model")

        self.assertEqual(str(cm.value), "Unsupported LLM provider: fake")


if __name__ == "__main__":
    unittest.main()
