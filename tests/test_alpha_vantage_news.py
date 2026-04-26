"""Tests for tradingagents/dataflows/alpha_vantage_news.py"""

from unittest.mock import patch, MagicMock
import pytest

from tradingagents.dataflows.alpha_vantage_news import (
    get_news,
    get_global_news,
    get_insider_transactions,
)


class TestGetNews:
    """Test get_news() function."""

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_returns_news_data(self, mock_api):
        """Should return news data for a ticker."""
        mock_api.return_value = '{"feed": [{"title": "Test News"}]}'

        result = get_news("IBM", "2024-01-01", "2024-01-31")

        assert "Test News" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_passes_correct_params(self, mock_api):
        """Should pass correct parameters to API."""
        mock_api.return_value = "{}"

        get_news("IBM", "2024-01-01", "2024-01-31")

        call_args = mock_api.call_args
        assert call_args[0][0] == "NEWS_SENTIMENT"
        params = call_args[0][1]
        assert params["tickers"] == "IBM"
        assert "time_from" in params
        assert "time_to" in params

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_empty_result(self, mock_api):
        """Should handle empty news result."""
        mock_api.return_value = "{}"

        result = get_news("IBM", "2024-01-01", "2024-01-31")

        assert result is not None

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_api_error(self, mock_api):
        """Should propagate API errors."""
        mock_api.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            get_news("IBM", "2024-01-01", "2024-01-31")

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_lowercase_ticker(self, mock_api):
        """Should handle lowercase ticker symbols."""
        mock_api.return_value = "{}"

        get_news("ibm", "2024-01-01", "2024-01-31")

        params = mock_api.call_args[0][1]
        assert params["tickers"] == "ibm"


class TestGetGlobalNews:
    """Test get_global_news() function."""

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_returns_global_news(self, mock_api):
        """Should return global news data."""
        mock_api.return_value = '{"feed": [{"title": "Global Markets News"}]}'

        result = get_global_news("2024-01-31", look_back_days=7, limit=50)

        assert "Global Markets News" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_calculates_correct_date_range(self, mock_api):
        """Should calculate correct start date based on look_back_days."""
        mock_api.return_value = "{}"

        get_global_news("2024-01-31", look_back_days=7)

        params = mock_api.call_args[0][1]
        # Should include time_from and time_to
        assert "time_from" in params
        assert "time_to" in params
        assert "20240124" in params["time_from"]  # 7 days before Jan 31
        assert "20240131" in params["time_to"]

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_passes_correct_topics(self, mock_api):
        """Should pass correct topics parameter."""
        mock_api.return_value = "{}"

        get_global_news("2024-01-31")

        params = mock_api.call_args[0][1]
        assert "topics" in params
        assert "financial_markets" in params["topics"]
        assert "economy_macro" in params["topics"]

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_respects_limit_parameter(self, mock_api):
        """Should respect the limit parameter."""
        mock_api.return_value = "{}"

        get_global_news("2024-01-31", limit=100)

        params = mock_api.call_args[0][1]
        assert params["limit"] == "100"

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_uses_default_limit(self, mock_api):
        """Should use default limit of 50."""
        mock_api.return_value = "{}"

        get_global_news("2024-01-31")

        params = mock_api.call_args[0][1]
        assert params["limit"] == "50"

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_uses_default_look_back_days(self, mock_api):
        """Should use default look_back_days of 7."""
        mock_api.return_value = "{}"

        get_global_news("2024-01-31")

        params = mock_api.call_args[0][1]
        assert "time_from" in params

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_api_error(self, mock_api):
        """Should propagate API errors."""
        mock_api.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            get_global_news("2024-01-31")

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_empty_result(self, mock_api):
        """Should handle empty news result."""
        mock_api.return_value = "{}"

        result = get_global_news("2024-01-31")

        assert result is not None

    def test_invalid_date_format_raises_error(self):
        """Should raise error for invalid date format."""
        with pytest.raises(Exception):  # ValueError from strptime
            get_global_news("not-a-date")


class TestGetInsiderTransactions:
    """Test get_insider_transactions() function."""

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_returns_insider_data(self, mock_api):
        """Should return insider transaction data."""
        mock_api.return_value = '{"data": [{"name": "John Doe"}]}'

        result = get_insider_transactions("IBM")

        assert "John Doe" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_passes_correct_symbol(self, mock_api):
        """Should pass correct symbol to API."""
        mock_api.return_value = "{}"

        get_insider_transactions("IBM")

        call_args = mock_api.call_args
        assert call_args[0][0] == "INSIDER_TRANSACTIONS"
        params = call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_lowercase_symbol(self, mock_api):
        """Should handle lowercase ticker symbols."""
        mock_api.return_value = "{}"

        get_insider_transactions("ibm")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "ibm"

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_empty_result(self, mock_api):
        """Should handle empty insider data result."""
        mock_api.return_value = "{}"

        result = get_insider_transactions("IBM")

        assert result is not None

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_handles_api_error(self, mock_api):
        """Should propagate API errors."""
        mock_api.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            get_insider_transactions("IBM")

    @patch("tradingagents.dataflows.alpha_vantage_news._make_api_request")
    def test_only_passes_symbol_parameter(self, mock_api):
        """Should only pass symbol parameter to API."""
        mock_api.return_value = "{}"

        get_insider_transactions("IBM")

        params = mock_api.call_args[0][1]
        assert list(params.keys()) == ["symbol"]