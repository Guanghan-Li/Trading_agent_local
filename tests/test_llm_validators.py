"""Tests for LLM validators module."""

import unittest
from unittest.mock import patch

import pytest

from tradingagents.llm_clients.validators import validate_model


@pytest.mark.unit
class TestValidateModel(unittest.TestCase):
    """Test validate_model() function for all providers."""

    def test_openai_valid_models(self):
        """Valid OpenAI models should pass validation."""
        valid_models = ["gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-4.1"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("openai", model))

    def test_openai_invalid_model(self):
        """Invalid OpenAI models should fail validation."""
        invalid_models = ["not-a-real-model", "gpt-fake", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("openai", model))

    def test_anthropic_valid_models(self):
        """Valid Anthropic models should pass validation."""
        valid_models = ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("anthropic", model))

    def test_anthropic_invalid_model(self):
        """Invalid Anthropic models should fail validation."""
        invalid_models = ["claude-fake", "not-a-claude", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("anthropic", model))

    def test_google_valid_models(self):
        """Valid Google models should pass validation."""
        valid_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash-preview"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("google", model))

    def test_google_invalid_model(self):
        """Invalid Google models should fail validation."""
        invalid_models = ["gemini-fake", "not-a-gemini", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("google", model))

    def test_xai_valid_models(self):
        """Valid xAI models should pass validation."""
        # Note: xAI catalog has grok-4-0709 and grok-4-1 variants, not plain grok-4
        valid_models = ["grok-4-0709", "grok-4-fast-non-reasoning", "grok-4-fast-reasoning"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("xai", model))

    def test_xai_invalid_model(self):
        """Invalid xAI models should fail validation."""
        invalid_models = ["xai-fake", "grok-fake", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("xai", model))

    def test_deepseek_valid_models(self):
        """Valid DeepSeek models should pass validation."""
        valid_models = ["deepseek-chat", "deepseek-reasoner"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("deepseek", model))

    def test_deepseek_invalid_model(self):
        """Invalid DeepSeek models should fail validation."""
        invalid_models = ["deepseek-fake", "not-a-deepseek", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("deepseek", model))

    def test_qwen_valid_models(self):
        """Valid Qwen models should pass validation."""
        valid_models = ["qwen3.5-flash", "qwen3.6-plus", "qwen3-max", "qwen-plus"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("qwen", model))

    def test_qwen_invalid_model(self):
        """Invalid Qwen models should fail validation."""
        invalid_models = ["qwen-fake", "not-a-qwen", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("qwen", model))

    def test_glm_valid_models(self):
        """Valid GLM models should pass validation."""
        valid_models = ["glm-4.7", "glm-5", "glm-5.1"]
        for model in valid_models:
            with self.subTest(model=model):
                self.assertTrue(validate_model("glm", model))

    def test_glm_invalid_model(self):
        """Invalid GLM models should fail validation."""
        invalid_models = ["glm-fake", "not-a-glm", ""]
        for model in invalid_models:
            with self.subTest(model=model):
                self.assertFalse(validate_model("glm", model))

    def test_ollama_accepts_any_model(self):
        """Ollama should accept any model without validation."""
        self.assertTrue(validate_model("ollama", "any-model"))
        self.assertTrue(validate_model("ollama", "custom-model"))
        self.assertTrue(validate_model("ollama", "qwen3:latest"))
        self.assertTrue(validate_model("OLLAMA", "qwen3:latest"))  # case insensitive

    def test_openrouter_accepts_any_model(self):
        """OpenRouter should accept any model without validation."""
        self.assertTrue(validate_model("openrouter", "any-model"))
        self.assertTrue(validate_model("openrouter", "anthropic/claude-3-opus"))
        self.assertTrue(validate_model("OPENROUTER", "custom-model"))  # case insensitive

    def test_provider_case_insensitive(self):
        """Provider names should be case insensitive for OpenAI, Anthropic, Google."""
        self.assertTrue(validate_model("OPENAI", "gpt-5.4-mini"))
        self.assertTrue(validate_model("Anthropic", "claude-sonnet-4-6"))
        self.assertTrue(validate_model("GOOGLE", "gemini-2.5-flash"))
        # Note: xAI provider name normalization needs explicit testing

    def test_unknown_provider_accepts_any_model(self):
        """Unknown providers should accept any model without validation."""
        self.assertTrue(validate_model("unknown-provider", "any-model"))
        self.assertTrue(validate_model("custom", "my-custom-model"))
        self.assertTrue(validate_model("new-provider", "new-model"))


@pytest.mark.unit
class TestValidatorsEdgeCases(unittest.TestCase):
    """Edge case tests for validators."""

    def test_empty_model_string(self):
        """Empty model string should fail validation for strict providers."""
        for provider in ["openai", "anthropic", "google", "xai", "deepseek", "qwen", "glm"]:
            with self.subTest(provider=provider):
                self.assertFalse(validate_model(provider, ""))

    def test_none_model(self):
        """None model should fail validation for strict providers."""
        for provider in ["openai", "anthropic", "google"]:
            with self.subTest(provider=provider):
                self.assertFalse(validate_model(provider, None))

    def test_whitespace_model(self):
        """Whitespace-only model should fail validation."""
        self.assertFalse(validate_model("openai", "   "))
        self.assertFalse(validate_model("anthropic", "\t"))

    def test_special_characters_in_model(self):
        """Models with special characters should fail for strict providers."""
        self.assertFalse(validate_model("openai", "model<script>"))
        self.assertFalse(validate_model("anthropic", "model\nwith\nnewlines"))


if __name__ == "__main__":
    unittest.main()
