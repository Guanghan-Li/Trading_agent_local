# Tests for tradingagents/graph/conditional_logic.py

import pytest
from unittest.mock import MagicMock
from tradingagents.agents.utils.agent_states import AgentState


class TestConditionalLogicInit:
    """Test ConditionalLogic initialization."""

    def test_init_default_values(self):
        """Should initialize with correct default values."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        assert logic.max_debate_rounds == 1
        assert logic.max_risk_discuss_rounds == 1

    def test_init_custom_values(self):
        """Should accept custom configuration values."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=3, max_risk_discuss_rounds=2)
        assert logic.max_debate_rounds == 3
        assert logic.max_risk_discuss_rounds == 2

    def test_init_zero_values(self):
        """Should handle zero configuration values."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=0, max_risk_discuss_rounds=0)
        assert logic.max_debate_rounds == 0
        assert logic.max_risk_discuss_rounds == 0

    def test_init_large_values(self):
        """Should handle large configuration values."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=100, max_risk_discuss_rounds=50)
        assert logic.max_debate_rounds == 100
        assert logic.max_risk_discuss_rounds == 50


class TestShouldContinueMarket:
    """Test should_continue_market method."""

    def _create_mock_message(self, has_tool_calls=False):
        """Helper to create mock message objects."""
        msg = MagicMock()
        msg.tool_calls = [{"name": "tool1", "args": {}}] if has_tool_calls else []
        return msg

    def _create_mock_state(self, last_message):
        """Helper to create mock state with messages."""
        state = AgentState(messages=[last_message])
        return state

    def test_with_tool_calls_returns_tools_market(self):
        """Should return tools_market when last message has tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=True)
        state = self._create_mock_state(msg)
        result = logic.should_continue_market(state)
        assert result == "tools_market"

    def test_without_tool_calls_returns_msg_clear(self):
        """Should return Msg Clear when no tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=False)
        state = self._create_mock_state(msg)
        result = logic.should_continue_market(state)
        assert result == "Msg Clear Market"

    def test_empty_messages_raises_error(self):
        """Should raise error when messages list is empty."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = AgentState(messages=[])
        with pytest.raises(IndexError):
            logic.should_continue_market(state)


class TestShouldContinueSocial:
    """Test should_continue_social method."""

    def _create_mock_message(self, has_tool_calls=False):
        """Helper to create mock message objects."""
        msg = MagicMock()
        msg.tool_calls = [{"name": "tool1", "args": {}}] if has_tool_calls else []
        return msg

    def _create_mock_state(self, last_message):
        """Helper to create mock state with messages."""
        state = AgentState(messages=[last_message])
        return state

    def test_with_tool_calls_returns_tools_social(self):
        """Should return tools_social when last message has tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=True)
        state = self._create_mock_state(msg)
        result = logic.should_continue_social(state)
        assert result == "tools_social"

    def test_without_tool_calls_returns_msg_clear_social(self):
        """Should return Msg Clear Social when no tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=False)
        state = self._create_mock_state(msg)
        result = logic.should_continue_social(state)
        assert result == "Msg Clear Social"


class TestShouldContinueNews:
    """Test should_continue_news method."""

    def _create_mock_message(self, has_tool_calls=False):
        """Helper to create mock message objects."""
        msg = MagicMock()
        msg.tool_calls = [{"name": "tool1", "args": {}}] if has_tool_calls else []
        return msg

    def _create_mock_state(self, last_message):
        """Helper to create mock state with messages."""
        state = AgentState(messages=[last_message])
        return state

    def test_with_tool_calls_returns_tools_news(self):
        """Should return tools_news when last message has tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=True)
        state = self._create_mock_state(msg)
        result = logic.should_continue_news(state)
        assert result == "tools_news"

    def test_without_tool_calls_returns_msg_clear_news(self):
        """Should return Msg Clear News when no tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=False)
        state = self._create_mock_state(msg)
        result = logic.should_continue_news(state)
        assert result == "Msg Clear News"


class TestShouldContinueFundamentals:
    """Test should_continue_fundamentals method."""

    def _create_mock_message(self, has_tool_calls=False):
        """Helper to create mock message objects."""
        msg = MagicMock()
        msg.tool_calls = [{"name": "tool1", "args": {}}] if has_tool_calls else []
        return msg

    def _create_mock_state(self, last_message):
        """Helper to create mock state with messages."""
        state = AgentState(messages=[last_message])
        return state

    def test_with_tool_calls_returns_tools_fundamentals(self):
        """Should return tools_fundamentals when last message has tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=True)
        state = self._create_mock_state(msg)
        result = logic.should_continue_fundamentals(state)
        assert result == "tools_fundamentals"

    def test_without_tool_calls_returns_msg_clear_fundamentals(self):
        """Should return Msg Clear Fundamentals when no tool calls."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        msg = self._create_mock_message(has_tool_calls=False)
        state = self._create_mock_state(msg)
        result = logic.should_continue_fundamentals(state)
        assert result == "Msg Clear Fundamentals"


class TestShouldContinueDebate:
    """Test should_continue_debate method."""

    def _create_mock_state(self, count, current_response):
        """Helper to create mock debate state."""
        from typing import Any

        class MockDebateState(dict):
            pass

        state = MockDebateState({
            "investment_debate_state": {
                "count": count,
                "current_response": current_response,
            }
        })
        return state

    def test_max_rounds_reached_returns_research_manager(self):
        """Should return Research Manager when count >= 2 * max_debate_rounds."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=1)
        state = self._create_mock_state(count=2, current_response="Neutral response")
        result = logic.should_continue_debate(state)
        assert result == "Research Manager"

    def test_max_rounds_exactly_reached(self):
        """Should return Research Manager at exact boundary."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=2)
        state = self._create_mock_state(count=4, current_response="Neutral")
        result = logic.should_continue_debate(state)
        assert result == "Research Manager"

    def test_bull_response_returns_bear_researcher(self):
        """Should return Bear Researcher when response starts with Bull."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_state(count=0, current_response="Bullish stance is strong")
        result = logic.should_continue_debate(state)
        assert result == "Bear Researcher"

    def test_bear_response_returns_bull_researcher(self):
        """Should return Bull Researcher when response starts with Bear."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_state(count=0, current_response="Bearish outlook confirmed")
        result = logic.should_continue_debate(state)
        assert result == "Bull Researcher"

    def test_neutral_response_returns_bull_researcher(self):
        """Should return Bull Researcher for neutral responses."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_state(count=0, current_response="Neutral stance, need more data")
        result = logic.should_continue_debate(state)
        assert result == "Bull Researcher"

    def test_bullish_case_insensitive(self):
        """Should handle bull/bear case-sensitively (startswith is case-sensitive)."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_state(count=0, current_response="BULLISH")
        result = logic.should_continue_debate(state)
        assert result == "Bull Researcher"

    def test_under_max_rounds_continues_debate(self):
        """Should continue debate when under max rounds."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=3)
        state = self._create_mock_state(count=4, current_response="Neutral")
        result = logic.should_continue_debate(state)
        assert result == "Bull Researcher"

    def test_empty_current_response(self):
        """Should handle empty current response."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_state(count=0, current_response="")
        result = logic.should_continue_debate(state)
        assert result == "Bull Researcher"


class TestShouldContinueRiskAnalysis:
    """Test should_continue_risk_analysis method."""

    def _create_mock_risk_state(self, count, latest_speaker):
        """Helper to create mock risk debate state."""
        from typing import Any

        class MockRiskState(dict):
            pass

        state = MockRiskState({
            "risk_debate_state": {
                "count": count,
                "latest_speaker": latest_speaker,
            }
        })
        return state

    def test_max_rounds_reached_returns_portfolio_manager(self):
        """Should return Portfolio Manager when count >= 3 * max_risk_discuss_rounds."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_risk_discuss_rounds=1)
        state = self._create_mock_risk_state(count=3, latest_speaker="Aggressive Analyst")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Portfolio Manager"

    def test_max_rounds_exactly_reached(self):
        """Should return Portfolio Manager at exact boundary."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_risk_discuss_rounds=2)
        state = self._create_mock_risk_state(count=6, latest_speaker="Neutral")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Portfolio Manager"

    def test_aggressive_speaker_returns_conservative_analyst(self):
        """Should return Conservative Analyst when aggressive just spoke."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="Aggressive Analyst")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Conservative Analyst"

    def test_conservative_speaker_returns_neutral_analyst(self):
        """Should return Neutral Analyst when conservative just spoke."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="Conservative Analyst")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Neutral Analyst"

    def test_neutral_speaker_returns_aggressive_analyst(self):
        """Should return Aggressive Analyst when neutral just spoke."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="Neutral Analyst")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Aggressive Analyst"

    def test_under_max_rounds_with_aggressive(self):
        """Should continue with conservative when under max rounds and aggressive spoke."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_risk_discuss_rounds=2)
        state = self._create_mock_risk_state(count=3, latest_speaker="Aggressive")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Conservative Analyst"

    def test_aggressive_case_insensitive(self):
        """Should handle aggressive case-sensitively (startswith is case-sensitive)."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="AGGRESSIVE ANALYST")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Aggressive Analyst"

    def test_conservative_case_insensitive(self):
        """Should handle conservative case-sensitively (startswith is case-sensitive)."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="CONSERVATIVE")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Aggressive Analyst"

    def test_empty_latest_speaker(self):
        """Should handle empty latest speaker."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Aggressive Analyst"

    def test_unknown_speaker_returns_aggressive(self):
        """Should return Aggressive Analyst for unknown speakers."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()
        state = self._create_mock_risk_state(count=0, latest_speaker="Unknown Analyst")
        result = logic.should_continue_risk_analysis(state)
        assert result == "Aggressive Analyst"


class TestConditionalLogicIntegration:
    """Integration tests for ConditionalLogic."""

    def test_all_continue_methods_work_independently(self):
        """All continue methods should work on separate states."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic()

        msg_with_tools = MagicMock()
        msg_with_tools.tool_calls = [{"name": "tool"}]
        msg_without_tools = MagicMock()
        msg_without_tools.tool_calls = []

        market_state = AgentState(messages=[msg_with_tools])
        social_state = AgentState(messages=[msg_without_tools])
        news_state = AgentState(messages=[msg_with_tools])
        fundamentals_state = AgentState(messages=[msg_without_tools])

        assert logic.should_continue_market(market_state) == "tools_market"
        assert logic.should_continue_social(social_state) == "Msg Clear Social"
        assert logic.should_continue_news(news_state) == "tools_news"
        assert logic.should_continue_fundamentals(fundamentals_state) == "Msg Clear Fundamentals"

    def test_debate_and_risk_have_independent_max_rounds(self):
        """Debate and risk analysis should have independent max round settings."""
        from tradingagents.graph.conditional_logic import ConditionalLogic

        logic = ConditionalLogic(max_debate_rounds=5, max_risk_discuss_rounds=2)

        class MockDebateState(dict):
            pass
        class MockRiskState(dict):
            pass

        debate_state = MockDebateState({
            "investment_debate_state": {"count": 10, "current_response": "Neutral"}
        })
        risk_state = MockRiskState({
            "risk_debate_state": {"count": 6, "latest_speaker": "Aggressive"}
        })

        assert logic.should_continue_debate(debate_state) == "Research Manager"
        assert logic.should_continue_risk_analysis(risk_state) == "Portfolio Manager"
