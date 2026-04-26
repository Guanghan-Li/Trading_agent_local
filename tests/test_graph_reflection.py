# Tests for tradingagents/graph/reflection.py

import pytest
from unittest.mock import MagicMock, Mock


class TestReflectorInit:
    """Test Reflector initialization and prompt generation."""

    def test_init_with_mock_llm(self):
        """Reflector should initialize with an LLM client."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        assert reflector.quick_thinking_llm is mock_llm

    def test_init_sets_log_reflection_prompt(self):
        """Reflector should generate log reflection prompt on init."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        assert reflector.log_reflection_prompt is not None
        assert isinstance(reflector.log_reflection_prompt, str)
        assert len(reflector.log_reflection_prompt) > 0

    def test_log_reflection_prompt_contains_key_elements(self):
        """Prompt should contain instructions for trading reflection."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "trading analyst" in prompt.lower()
        assert "prose" in prompt.lower()

    def test_multiple_init_instances_have_same_prompt(self):
        """Each instance should have the same reflection prompt."""
        from tradingagents.graph.reflection import Reflector

        mock_llm1 = MagicMock()
        mock_llm2 = MagicMock()
        reflector1 = Reflector(mock_llm1)
        reflector2 = Reflector(mock_llm2)
        assert reflector1.log_reflection_prompt == reflector2.log_reflection_prompt


class TestReflectOnFinalDecision:
    """Test the reflect_on_final_decision method."""

    def setup_method(self):
        """Set up test fixtures."""
        from tradingagents.graph.reflection import Reflector

        self.mock_llm = MagicMock()
        self.mock_response = MagicMock()
        self.mock_response.content = "The directional call was correct. The thesis held well."
        self.mock_llm.invoke.return_value = self.mock_response
        self.reflector = Reflector(self.mock_llm)

    def test_reflect_on_final_decision_success(self):
        """Should invoke LLM with correct messages and return content."""
        result = self.reflector.reflect_on_final_decision(
            final_decision="Buy AAPL at $150",
            raw_return=0.05,
            alpha_return=0.02,
        )
        self.mock_llm.invoke.assert_called_once()
        messages = self.mock_llm.invoke.call_args[0][0]
        assert len(messages) == 2
        assert messages[0][0] == "system"
        assert messages[1][0] == "human"
        assert "Buy AAPL at $150" in messages[1][1]
        assert result == "The directional call was correct. The thesis held well."

    def test_reflect_on_final_decision_positive_returns(self):
        """Should handle positive returns correctly."""
        self.mock_llm.invoke.return_value.content = "Good performance."
        result = self.reflector.reflect_on_final_decision(
            final_decision="Long position",
            raw_return=0.10,
            alpha_return=0.05,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "+10.0%" in messages[1][1]
        assert "+5.0%" in messages[1][1]

    def test_reflect_on_final_decision_negative_returns(self):
        """Should handle negative returns correctly."""
        self.mock_llm.invoke.return_value.content = "Poor performance."
        result = self.reflector.reflect_on_final_decision(
            final_decision="Short position",
            raw_return=-0.08,
            alpha_return=-0.03,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "-8.0%" in messages[1][1]
        assert "-3.0%" in messages[1][1]

    def test_reflect_on_final_decision_zero_returns(self):
        """Should handle zero returns correctly."""
        self.mock_llm.invoke.return_value.content = "Break even."
        result = self.reflector.reflect_on_final_decision(
            final_decision="Hold position",
            raw_return=0.0,
            alpha_return=0.0,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "+0.0%" in messages[1][1]
        assert "+0.0%" in messages[1][1]

    def test_reflect_on_final_decision_empty_decision(self):
        """Should handle empty final decision."""
        self.mock_llm.invoke.return_value.content = "Reflection."
        result = self.reflector.reflect_on_final_decision(
            final_decision="",
            raw_return=0.02,
            alpha_return=0.01,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "Final Decision:\n" in messages[1][1]
        assert "Empty" in messages[1][1] or "" in messages[1][1]

    def test_reflect_on_final_decision_very_large_returns(self):
        """Should handle very large returns correctly."""
        self.mock_llm.invoke.return_value.content = "Exceptional."
        result = self.reflector.reflect_on_final_decision(
            final_decision="Meme stock play",
            raw_return=1.50,
            alpha_return=1.20,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "+150.0%" in messages[1][1]
        assert "+120.0%" in messages[1][1]

    def test_reflect_on_final_decision_llm_returns_none_content(self):
        """Should handle LLM returning None content."""
        self.mock_llm.invoke.return_value.content = None
        result = self.reflector.reflect_on_final_decision(
            final_decision="Test decision",
            raw_return=0.05,
            alpha_return=0.02,
        )
        assert result is None

    def test_reflect_on_final_decision_llm_returns_empty_content(self):
        """Should handle LLM returning empty content."""
        self.mock_llm.invoke.return_value.content = ""
        result = self.reflector.reflect_on_final_decision(
            final_decision="Test decision",
            raw_return=0.05,
            alpha_return=0.02,
        )
        assert result == ""

    def test_reflect_on_final_decision_llm_raises_exception(self):
        """Should propagate exceptions from LLM."""
        self.mock_llm.invoke.side_effect = Exception("LLM error")
        with pytest.raises(Exception, match="LLM error"):
            self.reflector.reflect_on_final_decision(
                final_decision="Test decision",
                raw_return=0.05,
                alpha_return=0.02,
            )

    def test_reflect_on_final_decision_includes_system_prompt(self):
        """Should include system prompt in messages."""
        self.mock_llm.invoke.return_value.content = "Reflection."
        self.reflector.reflect_on_final_decision(
            final_decision="Test",
            raw_return=0.01,
            alpha_return=0.005,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        system_msg = messages[0]
        assert system_msg[0] == "system"
        assert len(system_msg[1]) > 100

    def test_reflect_on_final_decision_includes_human_prompt(self):
        """Should include human prompt with return data."""
        self.mock_llm.invoke.return_value.content = "Reflection."
        self.reflector.reflect_on_final_decision(
            final_decision="Test",
            raw_return=0.01,
            alpha_return=0.005,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        human_msg = messages[1]
        assert human_msg[0] == "human"
        assert "Raw return" in human_msg[1]
        assert "Alpha vs SPY" in human_msg[1]

    def test_reflect_on_final_decision_detailed_decision(self):
        """Should handle detailed multi-line decisions."""
        self.mock_llm.invoke.return_value.content = "Detailed reflection."
        detailed_decision = """Investment Thesis:
1. Strong quarterly earnings beat
2. New product launches
3. Favorable market conditions

Action: Long 100 shares at $150
Target: $175
Stop: $140
"""
        result = self.reflector.reflect_on_final_decision(
            final_decision=detailed_decision,
            raw_return=0.12,
            alpha_return=0.07,
        )
        messages = self.mock_llm.invoke.call_args[0][0]
        assert "Investment Thesis" in messages[1][1]
        assert "Long 100 shares" in messages[1][1]


class TestGetLogReflectionPrompt:
    """Test the _get_log_reflection_prompt method."""

    def test_prompt_instructs_on_format(self):
        """Prompt should instruct on prose format."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "plain prose" in prompt.lower() or "prose" in prompt.lower()

    def test_prompt_mentions_directionality(self):
        """Prompt should ask about directional call correctness."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "directional" in prompt.lower() or "direction" in prompt.lower()

    def test_prompt_mentions_alpha(self):
        """Prompt should mention alpha/performance metrics."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "alpha" in prompt.lower()

    def test_prompt_mentions_thesis(self):
        """Prompt should ask about investment thesis."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "thesis" in prompt.lower()

    def test_prompt_mentions_lesson(self):
        """Prompt should ask for a lesson to apply."""
        from tradingagents.graph.reflection import Reflector

        mock_llm = MagicMock()
        reflector = Reflector(mock_llm)
        prompt = reflector.log_reflection_prompt
        assert "lesson" in prompt.lower()
