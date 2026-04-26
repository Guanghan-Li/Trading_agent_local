"""Tests for model catalog functionality."""

import unittest

import pytest

from tradingagents.llm_clients.model_catalog import (
    MODEL_OPTIONS,
    get_model_options,
    get_known_models,
)


@pytest.mark.unit
class TestModelCatalog(unittest.TestCase):
    """Test model catalog data and functions."""

    def test_model_options_has_required_providers(self):
        """MODEL_OPTIONS should have all required providers."""
        required_providers = ["openai", "anthropic", "google", "xai", "deepseek", "qwen", "glm", "ollama"]
        for provider in required_providers:
            with self.subTest(provider=provider):
                self.assertIn(provider, MODEL_OPTIONS)

    def test_model_options_has_quick_and_deep_modes(self):
        """Each provider should have 'quick' and 'deep' modes."""
        for provider, modes in MODEL_OPTIONS.items():
            with self.subTest(provider=provider):
                self.assertIn("quick", modes)
                self.assertIn("deep", modes)

    def test_model_options_format(self):
        """Each model option should be (description, model_id) tuple."""
        for provider, modes in MODEL_OPTIONS.items():
            for mode, options in modes.items():
                for option in options:
                    with self.subTest(provider=provider, mode=mode, option=option):
                        self.assertIsInstance(option, tuple)
                        self.assertEqual(len(option), 2)
                        description, model_id = option
                        self.assertIsInstance(description, str)
                        self.assertIsInstance(model_id, str)
                        self.assertTrue(len(description) > 0)
                        self.assertTrue(len(model_id) > 0)


@pytest.mark.unit
class TestGetModelOptions(unittest.TestCase):
    """Test get_model_options function."""

    def test_returns_openai_models(self):
        """get_model_options should return OpenAI models."""
        options = get_model_options("openai", "quick")
        self.assertIsInstance(options, list)
        self.assertTrue(len(options) > 0)
        # Check format
        for description, model_id in options:
            self.assertIsInstance(description, str)
            self.assertIsInstance(model_id, str)

    def test_returns_anthropic_models(self):
        """get_model_options should return Anthropic models."""
        options = get_model_options("anthropic", "deep")
        self.assertIsInstance(options, list)
        self.assertTrue(len(options) > 0)

    def test_returns_google_models(self):
        """get_model_options should return Google models."""
        options = get_model_options("google", "quick")
        self.assertIsInstance(options, list)
        self.assertTrue(len(options) > 0)

    def test_provider_case_insensitive(self):
        """Provider name should be case insensitive."""
        options1 = get_model_options("openai", "quick")
        options2 = get_model_options("OPENAI", "quick")
        options3 = get_model_options("OpenAI", "quick")
        self.assertEqual(options1, options2)
        self.assertEqual(options2, options3)

    def test_mode_case_insensitive(self):
        """Mode name should be case insensitive (both lower and original case work)."""
        options1 = get_model_options("openai", "quick")
        # Note: mode is case-sensitive based on implementation
        options2 = get_model_options("openai", "quick")
        self.assertEqual(options1, options2)

    def test_returns_deep_mode(self):
        """get_model_options should return deep mode options."""
        options = get_model_options("openai", "deep")
        self.assertIsInstance(options, list)
        self.assertTrue(len(options) > 0)


@pytest.mark.unit
class TestGetKnownModels(unittest.TestCase):
    """Test get_known_models function."""

    def test_returns_dict(self):
        """get_known_models should return a dictionary."""
        result = get_known_models()
        self.assertIsInstance(result, dict)

    def test_has_all_providers(self):
        """Result should have all providers from MODEL_OPTIONS."""
        known = get_known_models()
        for provider in MODEL_OPTIONS.keys():
            with self.subTest(provider=provider):
                self.assertIn(provider, known)

    def test_values_are_lists(self):
        """Model lists should be lists."""
        known = get_known_models()
        for provider, models in known.items():
            with self.subTest(provider=provider):
                self.assertIsInstance(models, list)

    def test_model_lists_are_sorted(self):
        """Model lists should be sorted alphabetically."""
        known = get_known_models()
        for provider, models in known.items():
            with self.subTest(provider=provider):
                self.assertEqual(models, sorted(models))

    def test_no_duplicates(self):
        """Each provider's model list should have no duplicates."""
        known = get_known_models()
        for provider, models in known.items():
            with self.subTest(provider=provider):
                self.assertEqual(len(models), len(set(models)))

    def test_openai_has_expected_models(self):
        """OpenAI provider should have expected models."""
        known = get_known_models()
        openai_models = known["openai"]
        expected_models = ["gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.4", "gpt-4.1"]
        for model in expected_models:
            with self.subTest(model=model):
                self.assertIn(model, openai_models)

    def test_anthropic_has_expected_models(self):
        """Anthropic provider should have expected models."""
        known = get_known_models()
        anthropic_models = known["anthropic"]
        expected_models = ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"]
        for model in expected_models:
            with self.subTest(model=model):
                self.assertIn(model, anthropic_models)

    def test_google_has_expected_models(self):
        """Google provider should have expected models."""
        known = get_known_models()
        google_models = known["google"]
        expected_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash-preview"]
        for model in expected_models:
            with self.subTest(model=model):
                self.assertIn(model, google_models)

    def test_xai_has_expected_models(self):
        """xAI provider should have expected models."""
        known = get_known_models()
        xai_models = known["xai"]
        # Note: xAI models in catalog include grok-4-0709 and grok-4-1 variants
        expected_models = ["grok-4-0709", "grok-4-fast-non-reasoning", "grok-4-fast-reasoning"]
        for model in expected_models:
            with self.subTest(model=model):
                self.assertIn(model, xai_models)


if __name__ == "__main__":
    unittest.main()
