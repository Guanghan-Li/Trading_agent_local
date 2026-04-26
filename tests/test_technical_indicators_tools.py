"""Tests for tradingagents.agents.utils.technical_indicators_tools module."""

from unittest.mock import patch

import pytest

from tradingagents.agents.utils.technical_indicators_tools import get_indicators


class TestGetIndicatorsTool:
    """Tests for get_indicators LangChain tool."""

    def test_tool_has_correct_name(self):
        """Tool should be named 'get_indicators'."""
        assert get_indicators.name == "get_indicators"

    def test_tool_has_description(self):
        """Tool should have a description."""
        assert len(get_indicators.description) > 0

    def test_tool_has_required_params(self):
        """Tool should accept symbol, indicator, curr_date."""
        # Check that the tool function accepts required params
        tool_params = get_indicators.args_schema.__annotations__
        assert "symbol" in tool_params
        assert "indicator" in tool_params
        assert "curr_date" in tool_params

    def test_tool_has_optional_look_back_days(self):
        """Tool should accept optional look_back_days with default 30."""
        tool_params = get_indicators.args_schema.__annotations__
        assert "look_back_days" in tool_params


class TestGetIndicatorsSingleIndicator:
    """Tests for get_indicators with single indicator."""

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_single_indicator(self, mock_route):
        """Should call route_to_vendor once for single indicator."""
        mock_route.return_value = "RSI: 65.4"

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi",
            "curr_date": "2024-01-15",
            "look_back_days": 30,
        })

        mock_route.assert_called_once_with(
            "get_indicators", "AAPL", "rsi", "2024-01-15", 30
        )
        assert "RSI" in result

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_uppercase_indicator_normalized(self, mock_route):
        """Should normalize uppercase indicator to lowercase."""
        mock_route.return_value = "MACD data"

        get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "MACD",
            "curr_date": "2024-01-15",
        })

        mock_route.assert_called_once_with(
            "get_indicators", "AAPL", "macd", "2024-01-15", 30
        )


class TestGetIndicatorsMultipleIndicators:
    """Tests for get_indicators with comma-separated multiple indicators."""

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_comma_separated_indicators(self, mock_route):
        """Should call route_to_vendor once per indicator."""
        mock_route.side_effect = ["RSI: 65.4", "MACD: signal line"]

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi, macd",
            "curr_date": "2024-01-15",
        })

        assert mock_route.call_count == 2
        assert "RSI" in result
        assert "MACD" in result

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_multiple_indicators_with_whitespace(self, mock_route):
        """Should handle indicators with extra whitespace."""
        mock_route.side_effect = ["SMA: 150", "EMA: 155"]

        get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "  sma  ,  ema  ",
            "curr_date": "2024-01-15",
        })

        assert mock_route.call_count == 2

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_multiple_indicators_skips_empty(self, mock_route):
        """Should skip empty strings from split."""
        mock_route.side_effect = ["RSI: 65"]

        # ",".split(",") = ["", ""] - both empty after strip
        # But ",".strip(",") = "" - so "  ".strip() = "" is the key
        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "  ,  ",
            "curr_date": "2024-01-15",
        })

        # With no indicators, route_to_vendor should not be called
        assert result == ""
        mock_route.assert_not_called()

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_three_indicators(self, mock_route):
        """Should handle three or more indicators."""
        mock_route.side_effect = ["RSI", "MACD", "SMA"]

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi, macd, sma",
            "curr_date": "2024-01-15",
        })

        assert mock_route.call_count == 3


class TestGetIndicatorsErrorHandling:
    """Tests for get_indicators error handling."""

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_value_error_returns_error_message(self, mock_route):
        """Should return error string when ValueError raised."""
        mock_route.side_effect = ValueError("Invalid indicator")

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "invalid_indicator",
            "curr_date": "2024-01-15",
        })

        assert "Invalid indicator" in result

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_partial_failure_continues(self, mock_route):
        """Should continue processing remaining indicators after one fails."""
        mock_route.side_effect = [
            "RSI: 65.4",
            ValueError("MACD failed"),
        ]

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi, macd",
            "curr_date": "2024-01-15",
        })

        assert "RSI" in result
        assert "MACD failed" in result

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_multiple_value_errors(self, mock_route):
        """Should return error messages for each failed indicator."""
        mock_route.side_effect = [
            ValueError("Invalid indicator 1"),
            ValueError("Invalid indicator 2"),
        ]

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "bad1, bad2",
            "curr_date": "2024-01-15",
        })

        assert "Invalid indicator 1" in result
        assert "Invalid indicator 2" in result


class TestGetIndicatorsParameters:
    """Tests for get_indicators parameter handling."""

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_custom_look_back_days(self, mock_route):
        """Should use custom look_back_days value."""
        mock_route.return_value = "Data"

        get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi",
            "curr_date": "2024-01-15",
            "look_back_days": 60,
        })

        mock_route.assert_called_once_with(
            "get_indicators", "AAPL", "rsi", "2024-01-15", 60
        )

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_default_look_back_days(self, mock_route):
        """Should use default 30 days if look_back_days not specified."""
        mock_route.return_value = "Data"

        get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi",
            "curr_date": "2024-01-15",
        })

        mock_route.assert_called_once_with(
            "get_indicators", "AAPL", "rsi", "2024-01-15", 30
        )

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_forwarded_to_vendor(self, mock_route):
        """All parameters should be forwarded to route_to_vendor."""
        mock_route.return_value = "Indicators"

        result = get_indicators.invoke({
            "symbol": "TSLA",
            "indicator": "bollinger_bands",
            "curr_date": "2024-03-01",
            "look_back_days": 14,
        })

        mock_route.assert_called_once_with(
            "get_indicators", "TSLA", "bollinger_bands", "2024-03-01", 14
        )


class TestGetIndicatorsOutput:
    """Tests for get_indicators output formatting."""

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_single_result_not_double_newlines(self, mock_route):
        """Single indicator result should not have double newlines."""
        mock_route.return_value = "RSI: 65.4"

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi",
            "curr_date": "2024-01-15",
        })

        # No double newlines for single result
        assert not result.endswith("\n\n")

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_multiple_results_separated_by_newlines(self, mock_route):
        """Multiple results should be separated by newlines."""
        mock_route.side_effect = ["RSI: 65", "MACD: line"]

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "rsi, macd",
            "curr_date": "2024-01-15",
        })

        assert "\n\n" in result

    @patch("tradingagents.agents.utils.technical_indicators_tools.route_to_vendor")
    def test_returns_empty_string_for_no_indicators(self, mock_route):
        """Should handle empty indicator string gracefully."""
        # Empty string after split produces empty list
        mock_route.return_value = "Data"

        result = get_indicators.invoke({
            "symbol": "AAPL",
            "indicator": "",
            "curr_date": "2024-01-15",
        })

        assert result == ""
        mock_route.assert_not_called()
