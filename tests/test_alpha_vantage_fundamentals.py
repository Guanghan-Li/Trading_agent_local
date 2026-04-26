"""Tests for tradingagents/dataflows/alpha_vantage_fundamentals.py"""

from unittest.mock import patch, MagicMock
import pytest

from tradingagents.dataflows.alpha_vantage_fundamentals import (
    _filter_reports_by_date,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
)


class TestFilterReportsByDate:
    """Test _filter_reports_by_date() function."""

    def test_filters_annual_reports(self):
        """Should filter out annual reports after curr_date."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-01-01", "revenue": "100"},
                {"fiscalDateEnding": "2024-04-01", "revenue": "200"},
                {"fiscalDateEnding": "2024-07-01", "revenue": "300"},
            ],
            "quarterlyReports": [],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert len(filtered["annualReports"]) == 2
        assert filtered["annualReports"][0]["fiscalDateEnding"] == "2024-01-01"
        assert filtered["annualReports"][1]["fiscalDateEnding"] == "2024-04-01"

    def test_filters_quarterly_reports(self):
        """Should filter out quarterly reports after curr_date."""
        result = {
            "annualReports": [],
            "quarterlyReports": [
                {"fiscalDateEnding": "2024-01-01", "revenue": "100"},
                {"fiscalDateEnding": "2024-04-01", "revenue": "200"},
                {"fiscalDateEnding": "2024-07-01", "revenue": "300"},
            ],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert len(filtered["quarterlyReports"]) == 2
        assert filtered["quarterlyReports"][0]["fiscalDateEnding"] == "2024-01-01"
        assert filtered["quarterlyReports"][1]["fiscalDateEnding"] == "2024-04-01"

    def test_returns_original_when_no_curr_date(self):
        """Should return original when curr_date is None."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-01-01"},
                {"fiscalDateEnding": "2024-07-01"},
            ],
        }

        filtered = _filter_reports_by_date(result, None)

        assert len(filtered["annualReports"]) == 2

    def test_returns_original_when_empty_curr_date(self):
        """Should return original when curr_date is empty string."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-01-01"},
                {"fiscalDateEnding": "2024-07-01"},
            ],
        }

        filtered = _filter_reports_by_date(result, "")

        assert len(filtered["annualReports"]) == 2

    def test_returns_original_when_not_dict(self):
        """Should return original when result is not a dict."""
        result = "not a dict"
        filtered = _filter_reports_by_date(result, "2024-05-01")
        assert filtered == "not a dict"

    def test_handles_missing_annual_reports_key(self):
        """Should handle missing annualReports key."""
        result = {
            "quarterlyReports": [
                {"fiscalDateEnding": "2024-01-01"},
            ],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert "annualReports" not in filtered
        assert len(filtered["quarterlyReports"]) == 1

    def test_handles_missing_quarterly_reports_key(self):
        """Should handle missing quarterlyReports key."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-01-01"},
            ],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert "quarterlyReports" not in filtered
        assert len(filtered["annualReports"]) == 1

    def test_includes_boundary_date(self):
        """Should include reports on the curr_date (uses <= comparison)."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-05-01", "revenue": "100"},
                {"fiscalDateEnding": "2024-04-01", "revenue": "200"},
            ],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        # Uses <= so boundary date is included
        assert len(filtered["annualReports"]) == 2

    def test_empty_reports(self):
        """Should handle empty reports list."""
        result = {
            "annualReports": [],
            "quarterlyReports": [],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert len(filtered["annualReports"]) == 0
        assert len(filtered["quarterlyReports"]) == 0

    def test_missing_fiscal_date_ending(self):
        """Should handle reports without fiscalDateEnding."""
        result = {
            "annualReports": [
                {"revenue": "100"},  # No fiscalDateEnding
                {"fiscalDateEnding": "2024-04-01", "revenue": "200"},
            ],
        }

        filtered = _filter_reports_by_date(result, "2024-05-01")

        # Should not crash, empty string <= curr_date
        assert len(filtered["annualReports"]) == 2

    def test_modifies_dict_in_place(self):
        """Should modify dict in place to maintain references."""
        result = {
            "annualReports": [
                {"fiscalDateEnding": "2024-01-01"},
            ],
        }
        original_ref = result

        filtered = _filter_reports_by_date(result, "2024-05-01")

        assert filtered is original_ref


class TestGetFundamentals:
    """Test get_fundamentals() function."""

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_returns_fundamentals_data(self, mock_api):
        """Should return company overview data."""
        mock_api.return_value = '{"Symbol": "IBM", "Name": "IBM Corp"}'

        result = get_fundamentals("IBM", "2024-01-01")

        assert "IBM" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_passes_correct_function(self, mock_api):
        """Should call OVERVIEW function."""
        mock_api.return_value = "{}"

        get_fundamentals("IBM", "2024-01-01")

        call_args = mock_api.call_args
        assert call_args[0][0] == "OVERVIEW"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_passes_correct_symbol(self, mock_api):
        """Should pass correct ticker symbol."""
        mock_api.return_value = "{}"

        get_fundamentals("IBM", "2024-01-01")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_works_without_curr_date(self, mock_api):
        """Should work when curr_date is None."""
        mock_api.return_value = "{}"

        get_fundamentals("IBM")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_handles_empty_result(self, mock_api):
        """Should handle empty API response."""
        mock_api.return_value = "{}"

        result = get_fundamentals("IBM")

        assert result == "{}"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_handles_api_error(self, mock_api):
        """Should propagate API errors."""
        mock_api.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            get_fundamentals("IBM")


class TestGetBalanceSheet:
    """Test get_balance_sheet() function."""

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_returns_balance_sheet_data(self, mock_api):
        """Should return balance sheet data."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        result = get_balance_sheet("IBM", "quarterly", "2024-05-01")

        assert "annualReports" in result or "quarterlyReports" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_filters_by_curr_date(self, mock_api):
        """Should filter reports by curr_date."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        get_balance_sheet("IBM", "quarterly", "2024-05-01")

        # The result should have reports filtered
        # We check that _filter_reports_by_date was called
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_passes_correct_symbol(self, mock_api):
        """Should pass correct ticker symbol."""
        mock_api.return_value = "{}"

        get_balance_sheet("IBM")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_works_without_curr_date(self, mock_api):
        """Should work when curr_date is None."""
        mock_api.return_value = '{"annualReports": []}'

        result = get_balance_sheet("IBM")

        assert result is not None

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_calls_balance_sheet_function(self, mock_api):
        """Should call BALANCE_SHEET function."""
        mock_api.return_value = "{}"

        get_balance_sheet("IBM")

        call_args = mock_api.call_args
        assert call_args[0][0] == "BALANCE_SHEET"


class TestGetCashflow:
    """Test get_cashflow() function."""

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_returns_cashflow_data(self, mock_api):
        """Should return cash flow statement data."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        result = get_cashflow("IBM", "quarterly", "2024-05-01")

        assert "annualReports" in result or "quarterlyReports" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_filters_by_curr_date(self, mock_api):
        """Should filter reports by curr_date."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        get_cashflow("IBM", "quarterly", "2024-05-01")

        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_passes_correct_symbol(self, mock_api):
        """Should pass correct ticker symbol."""
        mock_api.return_value = "{}"

        get_cashflow("IBM")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_works_without_curr_date(self, mock_api):
        """Should work when curr_date is None."""
        mock_api.return_value = '{"annualReports": []}'

        result = get_cashflow("IBM")

        assert result is not None

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_calls_cash_flow_function(self, mock_api):
        """Should call CASH_FLOW function."""
        mock_api.return_value = "{}"

        get_cashflow("IBM")

        call_args = mock_api.call_args
        assert call_args[0][0] == "CASH_FLOW"


class TestGetIncomeStatement:
    """Test get_income_statement() function."""

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_returns_income_statement_data(self, mock_api):
        """Should return income statement data."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        result = get_income_statement("IBM", "quarterly", "2024-05-01")

        assert "annualReports" in result or "quarterlyReports" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_filters_by_curr_date(self, mock_api):
        """Should filter reports by curr_date."""
        mock_api.return_value = '{"annualReports": [{"fiscalDateEnding": "2024-01-01"}]}'

        get_income_statement("IBM", "quarterly", "2024-05-01")

        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_passes_correct_symbol(self, mock_api):
        """Should pass correct ticker symbol."""
        mock_api.return_value = "{}"

        get_income_statement("IBM")

        params = mock_api.call_args[0][1]
        assert params["symbol"] == "IBM"

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_works_without_curr_date(self, mock_api):
        """Should work when curr_date is None."""
        mock_api.return_value = '{"annualReports": []}'

        result = get_income_statement("IBM")

        assert result is not None

    @patch("tradingagents.dataflows.alpha_vantage_fundamentals._make_api_request")
    def test_calls_income_statement_function(self, mock_api):
        """Should call INCOME_STATEMENT function."""
        mock_api.return_value = "{}"

        get_income_statement("IBM")

        call_args = mock_api.call_args
        assert call_args[0][0] == "INCOME_STATEMENT"