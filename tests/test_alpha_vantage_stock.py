"""Tests for tradingagents/dataflows/alpha_vantage_stock.py"""

from datetime import datetime
from unittest.mock import patch, MagicMock
import pytest

from tradingagents.dataflows.alpha_vantage_stock import get_stock


class TestGetStock:
    """Test get_stock() function."""

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    @patch("tradingagents.dataflows.alpha_vantage_stock._filter_csv_by_date_range")
    def test_returns_filtered_csv_data(self, mock_filter, mock_api):
        """Should return CSV data filtered by date range."""
        mock_api.return_value = "timestamp,open,high\n2024-01-01,100,105"
        mock_filter.return_value = "timestamp,open,high\n2024-01-01,100,105"

        result = get_stock("IBM", "2024-01-01", "2024-01-31")

        assert "timestamp" in result
        mock_filter.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    def test_passes_correct_params(self, mock_api):
        """Should pass correct parameters to API."""
        mock_api.return_value = "timestamp,open\n2024-01-01,100"

        get_stock("IBM", "2024-01-01", "2024-01-31")

        call_args = mock_api.call_args
        assert call_args[0][0] == "TIME_SERIES_DAILY_ADJUSTED"
        params = call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    def test_uses_compact_outputsize_for_recent_dates(self, mock_api):
        """Should use compact outputsize for dates within 100 days."""
        mock_api.return_value = "timestamp,open\n2024-01-01,100"

        # Calculate 50 days ago (within 100 days threshold)
        from datetime import timedelta
        today = datetime.now()
        start_date = (today - timedelta(days=50)).strftime("%Y-%m-%d")

        get_stock("IBM", start_date, today.strftime("%Y-%m-%d"))

        params = mock_api.call_args[0][1]
        assert params["outputsize"] == "compact"

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    def test_uses_full_outputsize_for_old_dates(self, mock_api):
        """Should use full outputsize for dates older than 100 days."""
        mock_api.return_value = "timestamp,open\n2023-01-01,100"

        # A date range where start is more than 100 days ago
        get_stock("IBM", "2023-01-01", "2024-01-31")

        params = mock_api.call_args[0][1]
        assert params["outputsize"] == "full"

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    def test_passes_datatype_csv(self, mock_api):
        """Should request CSV datatype."""
        mock_api.return_value = "timestamp,open\n2024-01-01,100"

        get_stock("IBM", "2024-01-01", "2024-01-31")

        params = mock_api.call_args[0][1]
        assert params["datatype"] == "csv"

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    @patch("tradingagents.dataflows.alpha_vantage_stock._filter_csv_by_date_range")
    def test_filters_by_provided_date_range(self, mock_filter, mock_api):
        """Should filter API response by provided date range."""
        mock_api.return_value = "data"
        mock_filter.return_value = "filtered_data"

        get_stock("IBM", "2024-01-01", "2024-01-31")

        mock_filter.assert_called_once_with("data", "2024-01-01", "2024-01-31")

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    @patch("tradingagents.dataflows.alpha_vantage_stock._filter_csv_by_date_range")
    def test_handles_empty_api_response(self, mock_filter, mock_api):
        """Should handle empty API response gracefully."""
        mock_api.return_value = ""
        mock_filter.return_value = ""

        result = get_stock("IBM", "2024-01-01", "2024-01-31")

        assert result == ""

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    def test_handles_api_error(self, mock_api):
        """Should propagate API errors."""
        mock_api.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            get_stock("IBM", "2024-01-01", "2024-01-31")

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    @patch("tradingagents.dataflows.alpha_vantage_stock._filter_csv_by_date_range")
    def test_handles_lowercase_ticker(self, mock_filter, mock_api):
        """Should handle lowercase ticker symbols."""
        mock_api.return_value = "timestamp,open\n2024-01-01,100"
        mock_filter.return_value = "timestamp,open\n2024-01-01,100"

        result = get_stock("ibm", "2024-01-01", "2024-01-31")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "ibm"

    @patch("tradingagents.dataflows.alpha_vantage_stock._make_api_request")
    @patch("tradingagents.dataflows.alpha_vantage_stock._filter_csv_by_date_range")
    def test_invalid_date_format_handled_by_api(self, mock_filter, mock_api):
        """Should handle invalid date format - API will raise error."""
        mock_api.side_effect = Exception("Invalid date")

        with pytest.raises(Exception):
            get_stock("IBM", "invalid-date", "2024-01-31")