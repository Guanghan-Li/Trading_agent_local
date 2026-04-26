"""Tests for Azure OpenAI LLM client."""

import os
import unittest
import warnings
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.llm_clients.azure_client import AzureOpenAIClient, NormalizedAzureChatOpenAI


@pytest.mark.unit
class TestAzureOpenAIClient(unittest.TestCase):
    """Test AzureOpenAIClient functionality."""

    def setUp(self):
        self.patch_llm = patch(
            "tradingagents.llm_clients.azure_client.NormalizedAzureChatOpenAI"
        )
        self.mock_llm_class = self.patch_llm.start()

    def tearDown(self):
        self.patch_llm.stop()

    def test_init_stores_model(self):
        """AzureOpenAIClient should store the model."""
        client = AzureOpenAIClient("gpt-4-deployment")
        self.assertEqual(client.model, "gpt-4-deployment")

    def test_init_stores_base_url(self):
        """AzureOpenAIClient should store the optional base_url."""
        client = AzureOpenAIClient("gpt-4", base_url="https://custom.azure.api")
        self.assertEqual(client.base_url, "https://custom.azure.api")

    def test_init_stores_kwargs(self):
        """AzureOpenAIClient should store additional kwargs."""
        client = AzureOpenAIClient("gpt-4", timeout=30, max_retries=3)
        self.assertEqual(client.kwargs, {"timeout": 30, "max_retries": 3})

    def test_get_llm_returns_configured_instance(self):
        """get_llm should return NormalizedAzureChatOpenAI instance."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4-deployment")
            result = client.get_llm()
            self.mock_llm_class.assert_called_once()
            self.assertIsInstance(result, MagicMock)

    def test_get_llm_passes_model_name(self):
        """get_llm should pass model name to the LLM."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4-deployment")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["model"], "gpt-4-deployment")

    def test_get_llm_uses_deployment_name_from_env(self):
        """get_llm should use AZURE_OPENAI_DEPLOYMENT_NAME for azure_deployment."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "my-custom-deployment",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4-deployment")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["azure_deployment"], "my-custom-deployment")

    def test_get_llm_falls_back_to_model_when_no_deployment_env(self):
        """get_llm should use model name when AZURE_OPENAI_DEPLOYMENT_NAME not set."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }, clear=True):
            # Remove AZURE_OPENAI_DEPLOYMENT_NAME if it exists
            env_without_deployment = {
                "AZURE_OPENAI_API_KEY": "azure-key",
                "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
                "OPENAI_API_VERSION": "2025-03-01-preview"
            }
            with patch.dict(os.environ, env_without_deployment, clear=True):
                client = AzureOpenAIClient("gpt-4-deployment")
                client.get_llm()
                call_kwargs = self.mock_llm_class.call_args[1]
                self.assertEqual(call_kwargs["azure_deployment"], "gpt-4-deployment")

    def test_get_llm_passes_timeout(self):
        """get_llm should pass timeout to the LLM."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", timeout=60)
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["timeout"], 60)

    def test_get_llm_passes_max_retries(self):
        """get_llm should pass max_retries to the LLM."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", max_retries=5)
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["max_retries"], 5)

    def test_get_llm_passes_api_key(self):
        """get_llm should pass api_key to the LLM."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", api_key="user-key")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["api_key"], "user-key")

    def test_get_llm_passes_reasoning_effort(self):
        """get_llm should pass reasoning_effort to the LLM."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", reasoning_effort="high")
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["reasoning_effort"], "high")

    def test_get_llm_passes_callbacks(self):
        """get_llm should pass callbacks to the LLM."""
        callbacks = MagicMock()
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", callbacks=callbacks)
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["callbacks"], callbacks)

    def test_get_llm_passes_http_client(self):
        """get_llm should pass http_client to the LLM."""
        http_client = MagicMock()
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", http_client=http_client)
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["http_client"], http_client)

    def test_get_llm_passes_http_async_client(self):
        """get_llm should pass http_async_client to the LLM."""
        http_async_client = MagicMock()
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            client = AzureOpenAIClient("gpt-4", http_async_client=http_async_client)
            client.get_llm()
            call_kwargs = self.mock_llm_class.call_args[1]
            self.assertEqual(call_kwargs["http_async_client"], http_async_client)

    def test_validate_model_always_returns_true(self):
        """Azure accepts any deployed model name."""
        client = AzureOpenAIClient("any-model-name")
        self.assertTrue(client.validate_model())

    def test_get_llm_warns_for_any_model(self):
        """get_llm should NOT emit warning since Azure accepts any model."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4",
            "OPENAI_API_VERSION": "2025-03-01-preview"
        }):
            # Azure validate_model always returns True, so no warning should be emitted
            client = AzureOpenAIClient("any-model-name")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                client.get_llm()
            self.assertEqual(len(caught), 0)


@pytest.mark.unit
class TestNormalizedAzureChatOpenAI(unittest.TestCase):
    """Test NormalizedAzureChatOpenAI normalization."""

    def test_invoke_normalizes_content(self):
        """invoke should call normalize_content on result."""
        with patch(
            "tradingagents.llm_clients.azure_client.AzureChatOpenAI.invoke",
            return_value=MagicMock(content="raw response")
        ) as mock_super:
            llm = NormalizedAzureChatOpenAI(
                model="test",
                azure_deployment="test",
                api_version="2025-03-01-preview",
                azure_endpoint="https://test.openai.azure.com"
            )
            result = llm.invoke("test input")

            mock_super.assert_called_once_with("test input", None)
            self.assertEqual(result.content, "raw response")


if __name__ == "__main__":
    unittest.main()
