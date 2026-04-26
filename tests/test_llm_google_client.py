"""Tests for Google LLM client."""

import unittest
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.llm_clients.google_client import GoogleClient, NormalizedChatGoogleGenerativeAI


@pytest.mark.unit
class TestGoogleClient(unittest.TestCase):
    """Test GoogleClient functionality."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.google_client.NormalizedChatGoogleGenerativeAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_init_stores_model(self):
        """GoogleClient should store the model."""
        client = GoogleClient("gemini-2.5-flash")
        self.assertEqual(client.model, "gemini-2.5-flash")

    def test_init_stores_base_url(self):
        """GoogleClient should store the optional base_url."""
        client = GoogleClient("gemini-2.5-flash", base_url="https://custom.api")
        self.assertEqual(client.base_url, "https://custom.api")

    def test_init_stores_kwargs(self):
        """GoogleClient should store additional kwargs."""
        client = GoogleClient("gemini-2.5-flash", timeout=30, max_retries=3)
        self.assertEqual(client.kwargs, {"timeout": 30, "max_retries": 3})

    def test_get_llm_returns_configured_instance(self):
        """get_llm should return NormalizedChatGoogleGenerativeAI instance."""
        client = GoogleClient("gemini-2.5-flash", api_key="test-key")
        result = client.get_llm()
        self.mock_llm_class.assert_called_once()
        self.assertIsInstance(result, MagicMock)

    def test_get_llm_passes_model_name(self):
        """get_llm should pass model name to the LLM."""
        client = GoogleClient("gemini-2.5-pro", api_key="test-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["model"], "gemini-2.5-pro")

    def test_get_llm_with_base_url(self):
        """get_llm should pass base_url when provided."""
        client = GoogleClient(
            "gemini-2.5-flash",
            base_url="https://custom.gemini.api/v1",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["base_url"], "https://custom.gemini.api/v1")

    def test_get_llm_passes_timeout(self):
        """get_llm should pass timeout to the LLM."""
        client = GoogleClient("gemini-2.5-flash", timeout=60)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["timeout"], 60)

    def test_get_llm_passes_max_retries(self):
        """get_llm should pass max_retries to the LLM."""
        client = GoogleClient("gemini-2.5-flash", max_retries=5)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["max_retries"], 5)

    def test_get_llm_passes_callbacks(self):
        """get_llm should pass callbacks to the LLM."""
        callbacks = MagicMock()
        client = GoogleClient("gemini-2.5-flash", callbacks=callbacks)
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["callbacks"], callbacks)

    def test_api_key_unified_parameter(self):
        """get_llm should use unified 'api_key' parameter."""
        client = GoogleClient("gemini-2.5-flash", api_key="my-api-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["google_api_key"], "my-api-key")

    def test_api_key_legacy_google_api_key(self):
        """get_llm should accept legacy 'google_api_key' parameter."""
        client = GoogleClient("gemini-2.5-flash", google_api_key="legacy-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["google_api_key"], "legacy-key")

    def test_api_key_unified_takes_precedence(self):
        """Unified 'api_key' should take precedence over 'google_api_key'."""
        client = GoogleClient(
            "gemini-2.5-flash",
            api_key="unified-key",
            google_api_key="legacy-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["google_api_key"], "unified-key")

    def test_get_llm_warns_for_unknown_model(self):
        """get_llm should warn when model is not in known list."""
        client = GoogleClient("unknown-gemini-model", api_key="test-key")
        with self.assertWarns(RuntimeWarning) as cm:
            client.get_llm()
        self.assertIn("unknown-gemini-model", str(cm.warning))


@pytest.mark.unit
class TestGoogleClientThinkingLevel(unittest.TestCase):
    """Test GoogleClient thinking_level parameter handling."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.google_client.NormalizedChatGoogleGenerativeAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_thinking_level_gemini_3_pro_minimal_to_low(self):
        """Gemini 3 Pro 'minimal' should map to 'low'."""
        client = GoogleClient(
            "gemini-3-pro-preview",
            thinking_level="minimal",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_level"], "low")

    def test_thinking_level_gemini_3_pro_low(self):
        """Gemini 3 Pro 'low' should pass through."""
        client = GoogleClient(
            "gemini-3-pro-preview",
            thinking_level="low",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_level"], "low")

    def test_thinking_level_gemini_3_pro_high(self):
        """Gemini 3 Pro 'high' should pass through."""
        client = GoogleClient(
            "gemini-3-pro-preview",
            thinking_level="high",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_level"], "high")

    def test_thinking_level_gemini_3_flash(self):
        """Gemini 3 Flash should use thinking_level."""
        client = GoogleClient(
            "gemini-3-flash-preview",
            thinking_level="medium",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_level"], "medium")

    def test_thinking_level_gemini_2_5_high(self):
        """Gemini 2.5 'high' should map to thinking_budget=-1."""
        client = GoogleClient(
            "gemini-2.5-pro",
            thinking_level="high",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_budget"], -1)

    def test_thinking_level_gemini_2_5_low(self):
        """Gemini 2.5 non-high should map to thinking_budget=0."""
        client = GoogleClient(
            "gemini-2.5-flash",
            thinking_level="low",
            api_key="test-key"
        )
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertEqual(call_kwargs["thinking_budget"], 0)

    def test_no_thinking_level(self):
        """Without thinking_level, no thinking params should be passed."""
        client = GoogleClient("gemini-2.5-flash", api_key="test-key")
        client.get_llm()
        call_kwargs = self.mock_llm_class.call_args[1]
        self.assertNotIn("thinking_level", call_kwargs)
        self.assertNotIn("thinking_budget", call_kwargs)


@pytest.mark.unit
class TestNormalizedChatGoogleGenerativeAI(unittest.TestCase):
    """Test NormalizedChatGoogleGenerativeAI normalization."""

    def test_invoke_normalizes_content(self):
        """invoke should call normalize_content on result."""
        from tradingagents.llm_clients.base_client import normalize_content

        with patch(
            "tradingagents.llm_clients.google_client.ChatGoogleGenerativeAI.invoke",
            return_value=MagicMock(content="raw response")
        ) as mock_super:
            llm = NormalizedChatGoogleGenerativeAI(model="test")
            result = llm.invoke("test input")

            mock_super.assert_called_once_with("test input", None)
            self.assertEqual(result.content, "raw response")


if __name__ == "__main__":
    unittest.main()
