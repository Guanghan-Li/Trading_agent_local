"""Comprehensive tests for tradingagents.prediction_market.agents.trader.pm_trader module.

Tests cover:
- create_pm_trader function
- Trader node function behavior
- Memory integration
- State processing
- Response handling
"""

from unittest.mock import MagicMock, patch

import pytest

from tradingagents.prediction_market.agents.trader.pm_trader import create_pm_trader


class MockAIMessage:
    """Mock AIMessage for testing."""

    def __init__(self, content=""):
        self.content = content


class MockMemory:
    """Mock memory for testing."""

    def __init__(self, memories=None):
        self.memories = memories or []

    def get_memories(self, query, n_matches=2):
        return self.memories


class MockLLM:
    """Mock LLM for testing."""

    def __init__(self, response=None):
        self.response = response or MockAIMessage("Trade analysis complete")
        self.invoked = False
        self.messages = None

    def invoke(self, messages):
        self.invoked = True
        self.messages = messages
        return self.response


# =============================================================================
# Test create_pm_trader
# =============================================================================

class TestCreatePMTrader:
    """Tests for create_pm_trader function."""

    def test_create_pm_trader_returns_function(self):
        """Should return a callable function."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        result = create_pm_trader(mock_llm, mock_memory)
        assert callable(result)

    def test_trader_node_has_correct_name(self):
        """Trader node should have 'Trader' as name."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        trader = create_pm_trader(mock_llm, mock_memory)

        # The trader is a partial function
        assert trader.func.__name__ == "trader_node"

    def test_trader_node_extracts_state_fields(self):
        """Should extract all required fields from state."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Will it rain?",
            "investment_plan": "Buy YES",
            "event_report": "Event analysis...",
            "odds_report": "Odds analysis...",
            "information_report": "Information analysis...",
            "sentiment_report": "Sentiment analysis...",
        }

        result = trader(state)

        assert "messages" in result
        assert "trader_investment_plan" in result
        assert "sender" in result

    def test_trader_node_includes_all_reports_in_context(self):
        """Should include all analyst reports in the context."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test question?",
            "investment_plan": "Plan A",
            "event_report": "Event report content",
            "odds_report": "Odds report content",
            "information_report": "Information report content",
            "sentiment_report": "Sentiment report content",
        }

        trader(state)

        assert mock_llm.invoked
        # Check that all reports are mentioned in the messages
        messages_content = str(mock_llm.messages)
        assert "Event report content" in messages_content
        assert "Odds report content" in messages_content
        assert "Information report content" in messages_content
        assert "Sentiment report content" in messages_content

    def test_trader_node_uses_market_question(self):
        """Should include market question in the prompt."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Will Bitcoin reach 100k?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        messages_content = str(mock_llm.messages)
        assert "Will Bitcoin reach 100k?" in messages_content

    def test_trader_node_includes_investment_plan(self):
        """Should include investment plan in the prompt."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()
        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Recommended: Buy YES at 0.55",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        messages_content = str(mock_llm.messages)
        assert "Buy YES at 0.55" in messages_content


# =============================================================================
# Test Memory Integration
# =============================================================================

class TestTraderMemoryIntegration:
    """Tests for memory integration in trader."""

    def test_trader_calls_memory_get_memories(self):
        """Should call memory.get_memories with current situation."""
        mock_llm = MockLLM()
        mock_memory = MockMemory(memories=[])

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event report",
            "odds_report": "Odds report",
            "information_report": "Info report",
            "sentiment_report": "Sentiment report",
        }

        # Track if get_memories was called
        get_memories_called = []
        original_get_memories = mock_memory.get_memories

        def tracking_get_memories(query, n_matches=2):
            get_memories_called.append(query)
            return original_get_memories(query, n_matches)

        mock_memory.get_memories = tracking_get_memories
        trader(state)

        assert len(get_memories_called) == 1

    def test_trader_handles_past_memories(self):
        """Should include past memories in prompt when available."""
        mock_llm = MockLLM()
        mock_memory = MockMemory(
            memories=[
                {"recommendation": "Learned: Edge must exceed 5% threshold"},
                {"recommendation": "Remember: Price trends often mean-revert near events"},
            ]
        )

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        messages_content = str(mock_llm.messages)
        # Should include past memory content
        assert "Edge must exceed" in messages_content or "mean-revert" in messages_content

    def test_trader_handles_no_memories(self):
        """Should handle case when no past memories exist."""
        mock_llm = MockLLM()
        mock_memory = MockMemory(memories=None)

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        messages_content = str(mock_llm.messages)
        assert "No past memories found" in messages_content


# =============================================================================
# Test Response Handling
# =============================================================================

class TestTraderResponseHandling:
    """Tests for trader response handling."""

    def test_trader_returns_llm_response(self):
        """Should return the LLM response in messages."""
        mock_response = MockAIMessage("FINAL TRADE PROPOSAL: **BUY_YES**")
        mock_llm = MockLLM(response=mock_response)
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        result = trader(state)

        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "FINAL TRADE PROPOSAL: **BUY_YES**"

    def test_trader_includes_sender_name(self):
        """Should include 'Trader' as sender in result."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        result = trader(state)

        assert result["sender"] == "Trader"

    def test_trader_includes_trader_investment_plan(self):
        """Should include the LLM response as trader_investment_plan."""
        mock_response = MockAIMessage("Recommended action: Buy YES with 10% position")
        mock_llm = MockLLM(response=mock_response)
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        result = trader(state)

        assert result["trader_investment_plan"] == "Recommended action: Buy YES with 10% position"


# =============================================================================
# Test System Prompt Content
# =============================================================================

class TestTraderSystemPrompt:
    """Tests for trader system prompt content."""

    def test_trader_system_prompt_contains_kelly_criterion(self):
        """System prompt should mention Kelly Criterion."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        # Don't patch add_educational_use_context to test actual system prompt
        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        # Get the system message content (first message)
        system_message = mock_llm.messages[0]["content"]
        assert "KELLY" in system_message.upper() or "kelly" in system_message.lower()

    def test_trader_system_prompt_contains_edge_threshold(self):
        """System prompt should mention edge threshold."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        system_message = mock_llm.messages[0]["content"]
        assert "EDGE" in system_message.upper() or "edge" in system_message.lower()

    def test_trader_system_prompt_contains_trade_decisions(self):
        """System prompt should mention trade decision options."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        system_message = mock_llm.messages[0]["content"]
        # Should mention at least some decision options
        assert "BUY_YES" in system_message or "BUY_NO" in system_message or "PASS" in system_message

    def test_trader_system_prompt_mentions_final_trade_proposal(self):
        """System prompt should instruct to conclude with FINAL TRADE PROPOSAL."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        trader = create_pm_trader(mock_llm, mock_memory)

        state = {
            "market_question": "Test?",
            "investment_plan": "Plan",
            "event_report": "Event",
            "odds_report": "Odds",
            "information_report": "Info",
            "sentiment_report": "Sentiment",
        }

        trader(state)

        system_message = mock_llm.messages[0]["content"]
        assert "FINAL TRADE PROPOSAL" in system_message


# =============================================================================
# Test Educational Context
# =============================================================================

class TestTraderEducationalContext:
    """Tests for educational context integration."""

    def test_trader_calls_add_educational_use_context(self):
        """Should call add_educational_use_context for system prompt."""
        mock_llm = MockLLM()
        mock_memory = MockMemory()

        with patch(
            "tradingagents.prediction_market.agents.trader.pm_trader.add_educational_use_context",
            return_value="ENHANCED: prediction market trader context with educational info",
        ) as mock_add_context:
            trader = create_pm_trader(mock_llm, mock_memory)

            state = {
                "market_question": "Test?",
                "investment_plan": "Plan",
                "event_report": "Event",
                "odds_report": "Odds",
                "information_report": "Info",
                "sentiment_report": "Sentiment",
            }

            trader(state)

            mock_add_context.assert_called_once()
            # Check the system message contains the educational context
            assert "prediction market trader" in str(mock_llm.messages).lower()