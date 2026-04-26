"""Tests for tradingagents/dataflows/alpha_vantage_indicator.py"""

from datetime import datetime
from unittest.mock import patch, MagicMock
import pytest

from tradingagents.dataflows.alpha_vantage_indicator import get_indicator


class TestGetIndicator:
    """Test get_indicator() function with all indicators and edge cases."""

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_close_50_sma_success(self, mock_api):
        """Should return SMA data for close_50_sma indicator."""
        csv_data = """time,SMA
2024-01-01,100.0
2024-01-02,101.0
2024-01-03,102.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_50_sma", "2024-01-05", 10)

        assert "SMA" in result
        assert "close_50_sma" in result.lower() or "SMA" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_close_200_sma_success(self, mock_api):
        """Should return SMA data for close_200_sma indicator."""
        csv_data = """time,SMA
2024-01-01,100.0
2024-01-02,101.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_200_sma", "2024-01-05", 10)

        assert "SMA" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_close_10_ema_success(self, mock_api):
        """Should return EMA data for close_10_ema indicator."""
        csv_data = """time,EMA
2024-01-01,100.0
2024-01-02,101.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_10_ema", "2024-01-05", 10)

        assert "EMA" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_macd_success(self, mock_api):
        """Should return MACD data for macd indicator."""
        csv_data = """time,MACD,MACD_Signal,MACD_Hist
2024-01-01,100.0,101.0,1.0
2024-01-02,102.0,103.0,0.5
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "macd", "2024-01-05", 10)

        assert "MACD" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_macds_success(self, mock_api):
        """Should return MACD Signal data for macds indicator."""
        csv_data = """time,MACD,MACD_Signal,MACD_Hist
2024-01-01,100.0,101.0,1.0
2024-01-02,102.0,103.0,0.5
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "macds", "2024-01-05", 10)

        assert "MACD_Signal" in result or "Signal" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_macdh_success(self, mock_api):
        """Should return MACD Histogram data for macdh indicator."""
        csv_data = """time,MACD,MACD_Signal,MACD_Hist
2024-01-01,100.0,101.0,1.0
2024-01-02,102.0,103.0,0.5
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "macdh", "2024-01-05", 10)

        assert "MACD_Hist" in result or "Hist" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_rsi_success(self, mock_api):
        """Should return RSI data for rsi indicator."""
        csv_data = """time,RSI
2024-01-01,65.0
2024-01-02,68.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "rsi", "2024-01-05", 10, time_period=14)

        assert "RSI" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_boll_success(self, mock_api):
        """Should return Bollinger Middle Band data for boll indicator."""
        csv_data = """time,Real Middle Band,Real Upper Band,Real Lower Band
2024-01-01,100.0,110.0,90.0
2024-01-02,101.0,111.0,91.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "boll", "2024-01-05", 10)

        assert "Bollinger" in result or "Middle" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_boll_ub_success(self, mock_api):
        """Should return Bollinger Upper Band for boll_ub indicator."""
        csv_data = """time,Real Middle Band,Real Upper Band,Real Lower Band
2024-01-01,100.0,110.0,90.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "boll_ub", "2024-01-05", 10)

        assert "Upper" in result or "110" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_boll_lb_success(self, mock_api):
        """Should return Bollinger Lower Band for boll_lb indicator."""
        csv_data = """time,Real Middle Band,Real Upper Band,Real Lower Band
2024-01-01,100.0,110.0,90.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "boll_lb", "2024-01-05", 10)

        assert "Lower" in result or "90" in result
        mock_api.assert_called_once()

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_atr_success(self, mock_api):
        """Should return ATR data for atr indicator."""
        csv_data = """time,ATR
2024-01-01,1.5
2024-01-02,1.6
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "atr", "2024-01-05", 10, time_period=14)

        assert "ATR" in result
        mock_api.assert_called_once()

    def test_vwma_returns_message(self):
        """Should return informative message for vwma (not directly available)."""
        result = get_indicator("IBM", "vwma", "2024-01-05", 10)

        assert "VWMA" in result
        assert "not directly available" in result.lower() or "OHLCV" in result

    def test_unsupported_indicator_raises_error(self):
        """Should raise ValueError for unsupported indicators."""
        with pytest.raises(ValueError, match="not supported"):
            get_indicator("IBM", "unsupported_indicator", "2024-01-05", 10)

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_empty_data_returns_no_data_message(self, mock_api):
        """Should return 'No data available' message when API returns no matching data."""
        # CSV has data, but outside the date range
        csv_data = """time,SMA
2024-01-20,100.0
2024-01-21,101.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_50_sma", "2024-01-05", 10)

        assert "No data available" in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_header_missing_time_column_returns_error(self, mock_api):
        """Should return error when 'time' column is not found."""
        csv_data = """timestamp,SMA
2024-01-01,100.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_50_sma", "2024-01-05", 10)

        assert "Error" in result
        assert "'time' column not found" in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_missing_target_column_returns_error(self, mock_api):
        """Should return error when target column is not found."""
        csv_data = """time,EMA
2024-01-01,100.0
"""
        mock_api.return_value = csv_data

        # Request SMA but API returns EMA
        result = get_indicator("IBM", "close_50_sma", "2024-01-05", 10)

        assert "Error" in result or "'SMA' not found" in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_handles_api_exception(self, mock_api):
        """Should return error message on API exception."""
        mock_api.side_effect = Exception("API Error")

        result = get_indicator("IBM", "rsi", "2024-01-05", 10)

        assert "Error" in result
        assert "API Error" in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_filters_by_date_range(self, mock_api):
        """Should only include data within the specified date range."""
        csv_data = """time,SMA
2024-01-01,100.0
2024-01-02,101.0
2024-01-03,102.0
2024-01-04,103.0
2024-01-05,104.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "close_50_sma", "2024-01-04", 2)

        assert "2024-01-02" in result
        assert "2024-01-03" in result
        assert "2024-01-04" in result
        assert "2024-01-01" not in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_includes_indicator_description(self, mock_api):
        """Should include indicator description in result."""
        csv_data = """time,SMA
2024-01-01,100.0
"""
        mock_api.return_value = csv_data

        result = get_indicator("IBM", "rsi", "2024-01-05", 10)

        # RSI description should contain some key terms
        assert "trend" in result.lower() or "momentum" in result.lower() or "RSI" in result

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_custom_interval_parameter(self, mock_api):
        """Should pass custom interval parameter to API."""
        csv_data = """time,SMA
2024-01-01,100.0
"""
        mock_api.return_value = csv_data

        get_indicator("IBM", "close_50_sma", "2024-01-05", 10, interval="weekly")

        call_kwargs = mock_api.call_args[0][1]
        assert call_kwargs["interval"] == "weekly"

    @patch("tradingagents.dataflows.alpha_vantage_indicator._make_api_request")
    def test_custom_time_period_parameter(self, mock_api):
        """Should pass custom time_period parameter to API for RSI."""
        csv_data = """time,RSI
2024-01-01,65.0
"""
        mock_api.return_value = csv_data

        get_indicator("IBM", "rsi", "2024-01-05", 10, time_period=20)

        call_kwargs = mock_api.call_args[0][1]
        assert call_kwargs["time_period"] == "20"