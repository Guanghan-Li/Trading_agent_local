"""Tests for OpenAI LLM client."""

import os
import unittest
import warnings
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.llm_clients.openai_client import OpenAIClient, NormalizedChatOpenAI


@pytest.mark.unit
class TestOpenAIClient(unittest.TestCase):
    """Test OpenAIClient functionality."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.openai_client.NormalizedChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_init_stores_model(self):
        """OpenAIClient should store the model."""
        client = OpenAIClient("gpt-5.4-mini")
        self.assertEqual(client.model, "gpt-5.4-mini")

    def test_init_stores_base_url(self):
        """OpenAIClient should store the optional base_url."""
        client = OpenAIClient("gpt-5.4-mini", base_url="https://custom.api")
        self.assertEqual(client.base_url, "https://custom.api")

    def test_init_stores_provider(self):
        """OpenAIClient should store the provider (default: openai)."""
        client = OpenAIClient("gpt-5.4-mini")
        self.assertEqual(client.provider, "openai")

    def test_init_stores_custom_provider(self):
        """OpenAIClient should store custom provider."""
        client = OpenAIClient("gpt-5.4-mini", provider="xai")
        self.assertEqual(client.provider, "xai")

    def test_provider_case_insensitive(self):
        """Provider should be lowercased."""
        client = OpenAIClient("gpt-5.4-mini", provider="XAI")
        self.assertEqual(client.provider, "xai")

    def test_init_stores_kwargs(self):
        """OpenAIClient should store additional kwargs."""
        client = OpenAIClient("gpt-5.4-mini", timeout=30, max_retries=3)
        self.assertEqual(client.kwargs, {"timeout": 30, "max_retries": 3})

    def test_get_llm_returns_configured_instance(self):
        """get_llm should return NormalizedChatOpenAI instance."""
        client = OpenAIClient("gpt-5.4-mini", api_key="test-key")
        result = client.get_llm()
        self.mock_llm_class.assert_called_once()
        self.assertIsInstance(result, MagicMock)

    def test_get_llm_passes_model_name(self):
        """get_llm should pass model name to the LLM."""
        client = OpenAIClient("gpt-5.4-mini", api_key="test-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["model"], "gpt-5.4-mini")

    def test_get_llm_native_openai_uses_responses_api(self):
        """Native OpenAI provider should use Responses API."""
        client = OpenAIClient("gpt-5.4-mini", api_key="sk-test")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertTrue(call_kwargs["use_responses_api"])

    def test_get_llm_third_party_does_not_use_responses_api(self):
        """Third-party providers should not use Responses API."""
        client = OpenAIClient("grok-4", provider="xai")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertFalse(call_kwargs.get("use_responses_api", False))


@pytest.mark.unit
class TestOpenAIClientProviderConfig(unittest.TestCase):
    """Test OpenAIClient with different providers."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.openai_client.NormalizedChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_xai_provider_uses_correct_base_url(self):
        """xAI provider should use x.ai base URL."""
        client = OpenAIClient("grok-4", provider="xai")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://api.x.ai/v1")

    def test_xai_provider_reads_xai_api_key(self):
        """xAI provider should read XAI_API_KEY env var."""
        with patch.dict(os.environ, {"XAI_API_KEY": "xai-env-key"}):
            client = OpenAIClient("grok-4", provider="xai")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["api_key"], "xai-env-key")

    def test_xai_provider_user_key_takes_precedence(self):
        """User-provided api_key should take precedence over env var."""
        with patch.dict(os.environ, {"XAI_API_KEY": "xai-env-key"}):
            client = OpenAIClient("grok-4", provider="xai", api_key="user-key")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["api_key"], "user-key")

    def test_deepseek_provider_uses_correct_base_url(self):
        """DeepSeek provider should use correct base URL."""
        client = OpenAIClient("deepseek-chat", provider="deepseek")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://api.deepseek.com")

    def test_deepseek_provider_reads_deepseek_api_key(self):
        """DeepSeek provider should read DEEPSEEK_API_KEY env var."""
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "deepseek-env-key"}):
            client = OpenAIClient("deepseek-chat", provider="deepseek")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["api_key"], "deepseek-env-key")

    def test_qwen_provider_uses_correct_base_url(self):
        """Qwen provider should use correct base URL."""
        client = OpenAIClient("qwen3.5-flash", provider="qwen")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

    def test_glm_provider_uses_correct_base_url(self):
        """GLM provider should use correct base URL."""
        client = OpenAIClient("glm-4.7", provider="glm")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://api.z.ai/api/paas/v4/")

    def test_openrouter_provider_uses_correct_base_url(self):
        """OpenRouter provider should use correct base URL."""
        client = OpenAIClient("anthropic/claude-3-opus", provider="openrouter")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://openrouter.ai/api/v1")

    def test_ollama_provider_uses_localhost(self):
        """Ollama provider should use localhost base URL."""
        client = OpenAIClient("qwen3:latest", provider="ollama")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "http://localhost:11434/v1")

    def test_ollama_provider_uses_ollama_api_key(self):
        """Ollama provider should use 'ollama' as api_key."""
        client = OpenAIClient("qwen3:latest", provider="ollama")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["api_key"], "ollama")


@pytest.mark.unit
class TestOpenAIClientCustomBaseUrl(unittest.TestCase):
    """Test OpenAIClient with custom base_url."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.openai_client.NormalizedChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_custom_base_url_overrides_provider_default(self):
        """Custom base_url should be used for non-standard providers."""
        client = OpenAIClient(
            "custom-model",
            base_url="https://my-custom-api.com/v1",
            provider="custom"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://my-custom-api.com/v1")

    def test_custom_base_url_with_openai(self):
        """Custom base_url should be used even for openai provider."""
        client = OpenAIClient(
            "gpt-5.4-mini",
            base_url="https://my-proxy.com/openai/v1"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://my-proxy.com/openai/v1")


@pytest.mark.unit
class TestOpenAIClientPassthroughKwargs(unittest.TestCase):
    """Test OpenAIClient passes through expected kwargs."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.openai_client.NormalizedChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_passes_timeout(self):
        """get_llm should pass timeout."""
        client = OpenAIClient("gpt-5.4-mini", timeout=60)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["timeout"], 60)

    def test_passes_max_retries(self):
        """get_llm should pass max_retries."""
        client = OpenAIClient("gpt-5.4-mini", max_retries=5)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["max_retries"], 5)

    def test_passes_reasoning_effort(self):
        """get_llm should pass reasoning_effort."""
        client = OpenAIClient("gpt-5.4-mini", reasoning_effort="high")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["reasoning_effort"], "high")

    def test_passes_api_key(self):
        """get_llm should pass api_key."""
        client = OpenAIClient("gpt-5.4-mini", api_key="sk-test")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["api_key"], "sk-test")

    def test_passes_callbacks(self):
        """get_llm should pass callbacks."""
        callbacks = MagicMock()
        client = OpenAIClient("gpt-5.4-mini", callbacks=callbacks)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["callbacks"], callbacks)

    def test_passes_http_client(self):
        """get_llm should pass http_client."""
        http_client = MagicMock()
        client = OpenAIClient("gpt-5.4-mini", http_client=http_client)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["http_client"], http_client)

    def test_passes_http_async_client(self):
        """get_llm should pass http_async_client."""
        http_async_client = MagicMock()
        client = OpenAIClient("gpt-5.4-mini", http_async_client=http_async_client)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["http_async_client"], http_async_client)


@pytest.mark.unit
class TestOpenAIClientWarnings(unittest.TestCase):
    """Test OpenAIClient warning behavior."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.openai_client.NormalizedChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_get_llm_warns_for_unknown_openai_model(self):
        """get_llm should warn for unknown OpenAI model."""
        client = OpenAIClient("unknown-gpt-model")
        with self.assertWarns(RuntimeWarning) as cm:
            client.get_llm()
        self.assertIn("unknown-gpt-model", str(cm.warning))

    def test_get_llm_no_warning_for_openrouter(self):
        """get_llm should not warn for OpenRouter (accepts any model)."""
        client = OpenAIClient("any-model", provider="openrouter")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.get_llm()
        self.assertEqual(len(caught), 0)

    def test_get_llm_no_warning_for_ollama(self):
        """get_llm should not warn for Ollama (accepts any model)."""
        client = OpenAIClient("any-local-model", provider="ollama")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.get_llm()
        self.assertEqual(len(caught), 0)


@pytest.mark.unit
class TestNormalizedChatOpenAI(unittest.TestCase):
    """Test NormalizedChatOpenAI normalization."""

    def test_invoke_normalizes_content(self):
        """invoke should call normalize_content on result."""
        with patch(
            "tradingagents.llm_clients.openai_client.ChatOpenAI.invoke",
            return_value=MagicMock(content="raw response")
        ) as mock_super:
            llm = NormalizedChatOpenAI(model="test")
            result = llm.invoke("test input")

            mock_super.assert_called_once_with("test input", None)
            self.assertEqual(result.content, "raw response")

    def test_with_structured_output_default_to_function_calling(self):
        """with_structured_output should default to function_calling method."""
        with patch(
            "tradingagents.llm_clients.openai_client.ChatOpenAI.with_structured_output"
        ) as mock_super:
            mock_super.return_value = MagicMock()
            llm = NormalizedChatOpenAI(model="test")
            schema = {"type": "object", "properties": {"name": {"type": "string"}}}
            llm.with_structured_output(schema)

            mock_super.assert_called_once_with(schema, method="function_calling")

    def test_with_structured_output_respects_method(self):
        """with_structured_output should respect explicit method parameter."""
        with patch(
            "tradingagents.llm_clients.openai_client.ChatOpenAI.with_structured_output"
        ) as mock_super:
            mock_super.return_value = MagicMock()
            llm = NormalizedChatOpenAI(model="test")
            schema = {"type": "object"}
            llm.with_structured_output(schema, method="json_mode")

            mock_super.assert_called_once_with(schema, method="json_mode")


if __name__ == "__main__":
    unittest.main()
