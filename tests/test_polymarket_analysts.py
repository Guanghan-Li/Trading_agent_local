"""Comprehensive tests for prediction market analyst modules.

Tests cover:
- Event Analyst
- Information Analyst
- Odds Analyst
- Sentiment Analyst

Each analyst creates a node function that processes state and returns updated state.
"""

from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from langchain_core.runnables import RunnableLambda

from tradingagents.prediction_market.agents.analysts.event_analyst import (
    create_event_analyst,
)
from tradingagents.prediction_market.agents.analysts.information_analyst import (
    create_information_analyst,
)
from tradingagents.prediction_market.agents.analysts.odds_analyst import (
    create_odds_analyst,
)
from tradingagents.prediction_market.agents.analysts.sentiment_analyst import (
    create_sentiment_analyst,
)


class MockAIMessage:
    """Mock AIMessage for testing."""

    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class MockLLM:
    """Mock LLM for testing."""

    def __init__(self, response=None):
        self.response = response or MockAIMessage("Analysis complete")

    def bind_tools(self, tools):
        return RunnableLambda(lambda x: self.response)


def create_mock_chain(response):
    """Create a proper LangChain runnable that returns a response."""
    return RunnableLambda(lambda x: response)


# =============================================================================
# Test Event Analyst
# =============================================================================

class TestEventAnalyst:
    """Tests for create_event_analyst function."""

    def test_create_event_analyst_returns_function(self):
        """Should return a callable function."""
        mock_llm = MockLLM()
        result = create_event_analyst(mock_llm)
        assert callable(result)

    def test_event_analyst_extracts_state_fields(self):
        """Should extract required fields from state and return expected keys."""
        mock_llm = MockLLM(response=MockAIMessage("Analysis complete"))
        node = create_event_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert "messages" in result
        assert "event_report" in result

    def test_event_analyst_with_tool_calls(self):
        """Should handle response with tool calls - report should be empty."""
        mock_response = MockAIMessage(
            content="Looking up market info...",
            tool_calls=[
                {"name": "get_market_info", "args": {"market_id": "12345"}},
            ],
        )
        mock_llm = MockLLM(response=mock_response)
        node = create_event_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        # When tool calls are present, report should be empty
        assert result["event_report"] == ""

    def test_event_analyst_without_tool_calls(self):
        """Should set report content when no tool calls."""
        mock_response = MockAIMessage(content="Detailed analysis report...")
        mock_llm = MockLLM(response=mock_response)
        node = create_event_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["event_report"] == "Detailed analysis report..."

    def test_event_analyst_adds_educational_context(self):
        """Should call add_educational_use_context."""
        mock_llm = MockLLM()
        node = create_event_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
            return_value="enhanced context",
        ) as mock_add_context:
            node(state)
            mock_add_context.assert_called_once()


# =============================================================================
# Test Information Analyst
# =============================================================================

class TestInformationAnalyst:
    """Tests for create_information_analyst function."""

    def test_create_information_analyst_returns_function(self):
        """Should return a callable function."""
        mock_llm = MockLLM()
        result = create_information_analyst(mock_llm)
        assert callable(result)

    def test_information_analyst_extracts_state_fields(self):
        """Should extract required fields from state."""
        mock_llm = MockLLM(response=MockAIMessage("Analysis complete"))
        node = create_information_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.information_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert "messages" in result
        assert "information_report" in result

    def test_information_analyst_with_tool_calls(self):
        """Should handle response with tool calls - report should be empty."""
        mock_response = MockAIMessage(
            content="Searching for news...",
            tool_calls=[{"name": "get_news"}],
        )
        mock_llm = MockLLM(response=mock_response)
        node = create_information_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.information_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["information_report"] == ""

    def test_information_analyst_without_tool_calls(self):
        """Should set report content when no tool calls."""
        mock_response = MockAIMessage(content="News analysis report...")
        mock_llm = MockLLM(response=mock_response)
        node = create_information_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.information_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["information_report"] == "News analysis report..."


# =============================================================================
# Test Odds Analyst
# =============================================================================

class TestOddsAnalyst:
    """Tests for create_odds_analyst function."""

    def test_create_odds_analyst_returns_function(self):
        """Should return a callable function."""
        mock_llm = MockLLM()
        result = create_odds_analyst(mock_llm)
        assert callable(result)

    def test_odds_analyst_extracts_state_fields(self):
        """Should extract required fields from state."""
        mock_llm = MockLLM(response=MockAIMessage("Analysis complete"))
        node = create_odds_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.odds_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert "messages" in result
        assert "odds_report" in result

    def test_odds_analyst_with_tool_calls(self):
        """Should handle response with tool calls - report should be empty."""
        mock_response = MockAIMessage(
            content="Checking market data...",
            tool_calls=[{"name": "get_market_info"}],
        )
        mock_llm = MockLLM(response=mock_response)
        node = create_odds_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.odds_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["odds_report"] == ""

    def test_odds_analyst_without_tool_calls(self):
        """Should set report content when no tool calls."""
        mock_response = MockAIMessage(content="Odds analysis report...")
        mock_llm = MockLLM(response=mock_response)
        node = create_odds_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.odds_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["odds_report"] == "Odds analysis report..."


# =============================================================================
# Test Sentiment Analyst
# =============================================================================

class TestSentimentAnalyst:
    """Tests for create_sentiment_analyst function."""

    def test_create_sentiment_analyst_returns_function(self):
        """Should return a callable function."""
        mock_llm = MockLLM()
        result = create_sentiment_analyst(mock_llm)
        assert callable(result)

    def test_sentiment_analyst_extracts_state_fields(self):
        """Should extract required fields from state."""
        mock_llm = MockLLM(response=MockAIMessage("Analysis complete"))
        node = create_sentiment_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Will it rain?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.sentiment_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert "messages" in result
        assert "sentiment_report" in result

    def test_sentiment_analyst_with_tool_calls(self):
        """Should handle response with tool calls - report should be empty."""
        mock_response = MockAIMessage(
            content="Checking sentiment...",
            tool_calls=[{"name": "get_news"}],
        )
        mock_llm = MockLLM(response=mock_response)
        node = create_sentiment_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.sentiment_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["sentiment_report"] == ""

    def test_sentiment_analyst_without_tool_calls(self):
        """Should set report content when no tool calls."""
        mock_response = MockAIMessage(content="Sentiment analysis report...")
        mock_llm = MockLLM(response=mock_response)
        node = create_sentiment_analyst(mock_llm)

        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        with patch(
            "tradingagents.prediction_market.agents.analysts.sentiment_analyst.add_educational_use_context",
            return_value="mocked context",
        ):
            result = node(state)

        assert result["sentiment_report"] == "Sentiment analysis report..."


# =============================================================================
# Test Common Patterns Across Analysts
# =============================================================================

class TestAnalystCommonPatterns:
    """Tests for common patterns across all analysts."""

    def test_all_analysts_return_messages_in_result(self):
        """All analysts should include messages in their result."""
        state = {
            "trade_date": "2026-04-26",
            "market_id": "12345",
            "market_question": "Test?",
            "messages": [],
        }

        for create_analyst in [
            create_event_analyst,
            create_information_analyst,
            create_odds_analyst,
            create_sentiment_analyst,
        ]:
            mock_response = MockAIMessage("test report")
            mock_llm = MockLLM(response=mock_response)
            node = create_analyst(mock_llm)

            with patch(
                "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
                return_value="mocked",
            ):
                result = node(state)
                assert "messages" in result
                assert len(result["messages"]) == 1  # Should include the result message

    def test_all_analysts_bind_tools(self):
        """All analysts should bind tools to the LLM."""
        for create_analyst in [
            create_event_analyst,
            create_information_analyst,
            create_odds_analyst,
            create_sentiment_analyst,
        ]:
            mock_response = MockAIMessage("test report")
            mock_llm = MockLLM(response=mock_response)
            node = create_analyst(mock_llm)

            state = {
                "trade_date": "2026-04-26",
                "market_id": "12345",
                "market_question": "Test?",
                "messages": [],
            }

            with patch(
                "tradingagents.prediction_market.agents.analysts.event_analyst.add_educational_use_context",
                return_value="mocked",
            ):
                result = node(state)
                # If we got here without error, tools were bound correctly
                assert "messages" in result