"""Tests for tradingagents/dataflows/y_finance.py and yfinance_news.py"""

from unittest.mock import patch, MagicMock
from datetime import datetime
import pandas as pd
import pytest

from tradingagents.dataflows.y_finance import (
    get_YFin_data_online,
    get_stock_stats_indicators_window,
    get_stockstats_indicator,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_insider_transactions,
    _get_stock_stats_bulk,
)
from tradingagents.dataflows.yfinance_news import (
    _extract_article_data,
    get_news_yfinance,
    get_global_news_yfinance,
)


# =============================================================================
# Sample Data Fixtures
# =============================================================================

def _make_ohlcv_df(dates, with_tz=False):
    """Create a standard OHLCV DataFrame for mocking with Date column."""
    n = len(dates)
    tz = "UTC" if with_tz else None
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": [100.0] * n,
            "High": [105.0] * n,
            "Low": [95.0] * n,
            "Close": [100.0] * n,
            "Volume": [1000000] * n,
        },
    )
    df.set_index(pd.DatetimeIndex(dates, tz=tz), inplace=True)
    return df


def _make_financial_df(dates):
    """Create a financial DataFrame with dates as columns."""
    n = len(dates)
    return pd.DataFrame(
        {"TotalAssets": [100.0] * n},
        index=["TotalAssets"],
    ).T.set_index(pd.DatetimeIndex(dates).rename("Date"))


# =============================================================================
# Tests for _extract_article_data (yfinance_news.py)
# =============================================================================

class TestExtractArticleData:
    """Test _extract_article_data() helper function."""

    def test_extracts_nested_content_structure(self):
        """Should extract data from nested content structure."""
        article = {
            "content": {
                "title": "Test Title",
                "summary": "Test summary text",
                "provider": {"displayName": "Test Provider"},
                "canonicalUrl": {"url": "https://example.com/article"},
                "pubDate": "2024-01-15T10:00:00Z",
            }
        }
        result = _extract_article_data(article)

        assert result["title"] == "Test Title"
        assert result["summary"] == "Test summary text"
        assert result["publisher"] == "Test Provider"
        assert result["link"] == "https://example.com/article"
        assert result["pub_date"] is not None

    def test_extracts_flat_content_structure(self):
        """Should extract data from flat content structure."""
        article = {
            "title": "Flat Title",
            "summary": "Flat summary",
            "publisher": "Flat Publisher",
            "link": "https://example.com/flat",
        }
        result = _extract_article_data(article)

        assert result["title"] == "Flat Title"
        assert result["summary"] == "Flat summary"
        assert result["publisher"] == "Flat Publisher"
        assert result["link"] == "https://example.com/flat"
        assert result["pub_date"] is None

    def test_handles_click_through_url(self):
        """Should extract URL from clickThroughUrl when canonicalUrl is missing."""
        article = {
            "content": {
                "title": "Title",
                "summary": "Summary",
                "provider": {"displayName": "Provider"},
                "clickThroughUrl": {"url": "https://example.com/click"},
            }
        }
        result = _extract_article_data(article)
        assert result["link"] == "https://example.com/click"

    def test_handles_missing_optional_fields(self):
        """Should handle missing optional fields gracefully."""
        article = {"content": {"title": "Only Title"}}
        result = _extract_article_data(article)

        assert result["title"] == "Only Title"
        assert result["summary"] == ""
        assert result["publisher"] == "Unknown"
        assert result["link"] == ""
        assert result["pub_date"] is None

    def test_handles_invalid_pub_date_format(self):
        """Should handle invalid pub date format gracefully."""
        article = {
            "content": {
                "title": "Title",
                "pubDate": "invalid-date-format",
            }
        }
        result = _extract_article_data(article)
        assert result["pub_date"] is None

    def test_handles_empty_article(self):
        """Should handle empty article with defaults."""
        article = {}
        result = _extract_article_data(article)

        assert result["title"] == "No title"
        assert result["summary"] == ""
        assert result["publisher"] == "Unknown"
        assert result["link"] == ""
        assert result["pub_date"] is None


# =============================================================================
# Tests for get_news_yfinance (yfinance_news.py)
# =============================================================================

class TestGetNewsYfinance:
    """Test get_news_yfinance() function."""

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_returns_news_for_ticker(self, mock_retry, mock_ticker_class):
        """Should return formatted news articles for a ticker."""
        mock_stock = MagicMock()
        mock_retry.return_value = [
            {
                "content": {
                    "title": "Test News Article",
                    "summary": "This is a test summary",
                    "provider": {"displayName": "Test News"},
                    "canonicalUrl": {"url": "https://example.com/news"},
                    "pubDate": "2024-01-15T10:00:00Z",
                }
            }
        ]
        mock_stock.get_news.return_value = mock_retry.return_value
        mock_ticker_class.return_value = mock_stock

        result = get_news_yfinance("AAPL", "2024-01-01", "2024-01-31")

        assert "AAPL" in result
        assert "Test News Article" in result
        mock_ticker_class.assert_called_once_with("AAPL")

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_handles_empty_news_result(self, mock_retry, mock_ticker_class):
        """Should handle empty news result."""
        mock_stock = MagicMock()
        mock_retry.return_value = []
        mock_ticker_class.return_value = mock_stock

        result = get_news_yfinance("AAPL", "2024-01-01", "2024-01-31")

        assert "No news found" in result

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_filters_by_date_range(self, mock_retry, mock_ticker_class):
        """Should filter news by date range."""
        mock_stock = MagicMock()
        mock_retry.return_value = [
            {
                "content": {
                    "title": "Old Article",
                    "summary": "Old summary",
                    "provider": {"displayName": "News"},
                    "pubDate": "2023-06-01T10:00:00Z",
                }
            }
        ]
        mock_ticker_class.return_value = mock_stock

        result = get_news_yfinance("AAPL", "2024-01-01", "2024-01-31")

        # Old article should be filtered out
        assert "No news found" in result

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_handles_flat_article_structure(self, mock_retry, mock_ticker_class):
        """Should handle flat article structure (no content wrapper)."""
        mock_stock = MagicMock()
        mock_retry.return_value = [
            {
                "title": "Flat News",
                "summary": "Flat summary",
                "publisher": "Flat Publisher",
                "link": "https://example.com/news",
            }
        ]
        mock_ticker_class.return_value = mock_stock

        result = get_news_yfinance("AAPL", "2024-01-01", "2024-01-31")

        assert "Flat News" in result

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should return error string when API fails."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_news_yfinance("AAPL", "2024-01-01", "2024-01-31")

        assert "Error fetching news" in result

    @patch("tradingagents.dataflows.yfinance_news.yf.Ticker")
    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    def test_handles_invalid_ticker(self, mock_retry, mock_ticker_class):
        """Should handle invalid ticker gracefully."""
        mock_retry.return_value = None
        mock_stock = MagicMock()
        mock_stock.get_news.return_value = None
        mock_ticker_class.return_value = mock_stock

        result = get_news_yfinance("INVALID", "2024-01-01", "2024-01-31")

        assert "No news found" in result

    def test_invalid_date_format_returns_error(self):
        """Should return error string for invalid date format."""
        result = get_news_yfinance("AAPL", "not-a-date", "2024-01-31")

        assert "Error fetching news" in result


# =============================================================================
# Tests for get_global_news_yfinance (yfinance_news.py)
# =============================================================================

class TestGetGlobalNewsYfinance:
    """Test get_global_news_yfinance() function."""

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_returns_global_news(self, mock_search_class, mock_retry):
        """Should return formatted global news articles."""
        mock_retry.return_value = MagicMock(
            news=[
                {
                    "content": {
                        "title": "Global News Title",
                        "summary": "Global summary",
                        "provider": {"displayName": "Global News"},
                        "canonicalUrl": {"url": "https://example.com/global"},
                        "pubDate": "2024-01-15T10:00:00Z",
                    }
                }
            ]
        )
        mock_search_class.return_value = mock_retry.return_value

        result = get_global_news_yfinance("2024-01-31", look_back_days=7, limit=10)

        assert "Global Market News" in result
        assert "Global News Title" in result

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_calculates_correct_date_range(self, mock_search_class, mock_retry):
        """Should calculate correct start date based on look_back_days."""
        mock_retry.return_value = MagicMock(news=[])
        mock_search_class.return_value = mock_retry.return_value

        result = get_global_news_yfinance("2024-01-31", look_back_days=7, limit=10)

        # Should contain date range in output
        assert "2024-01-24" in result or "2024-01-31" in result

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_respects_limit_parameter(self, mock_search_class, mock_retry):
        """Should respect the limit parameter."""
        mock_retry.return_value = MagicMock(news=[])
        mock_search_class.return_value = mock_retry.return_value

        result = get_global_news_yfinance("2024-01-31", look_back_days=7, limit=5)

        assert result is not None

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_handles_empty_result(self, mock_search_class, mock_retry):
        """Should handle empty news result."""
        mock_retry.return_value = MagicMock(news=[])
        mock_search_class.return_value = mock_retry.return_value

        result = get_global_news_yfinance("2024-01-31")

        assert "No global news found" in result

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_handles_flat_article_structure(self, mock_search_class, mock_retry):
        """Should handle flat article structure."""
        mock_retry.return_value = MagicMock(
            news=[
                {
                    "title": "Flat Global News",
                    "summary": "Flat summary",
                    "publisher": "Flat Publisher",
                    "link": "https://example.com/news",
                }
            ]
        )
        mock_search_class.return_value = mock_retry.return_value

        result = get_global_news_yfinance("2024-01-31", look_back_days=7, limit=10)

        assert "Flat Global News" in result

    @patch("tradingagents.dataflows.yfinance_news.yf_retry")
    @patch("tradingagents.dataflows.yfinance_news.yf.Search")
    def test_handles_api_error(self, mock_search_class, mock_retry):
        """Should return error string when API fails."""
        mock_retry.side_effect = Exception("API Error")

        result = get_global_news_yfinance("2024-01-31")

        assert "Error fetching global news" in result

    def test_invalid_date_format_returns_error(self):
        """Should return error string for invalid date format."""
        result = get_global_news_yfinance("not-a-date")

        assert "Error fetching global news" in result


# =============================================================================
# Tests for get_YFin_data_online (y_finance.py)
# =============================================================================

class TestGetYFinDataOnline:
    """Test get_YFin_data_online() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_stock_data(self, mock_retry, mock_ticker_class):
        """Should return stock data for a valid ticker."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", "2024-01-03", freq="D")
        mock_history = _make_ohlcv_df(dates)
        mock_retry.return_value = mock_history
        mock_ticker.history.return_value = mock_history
        mock_ticker_class.return_value = mock_ticker

        result = get_YFin_data_online("AAPL", "2024-01-01", "2024-01-03")

        assert "AAPL" in result
        assert "Stock data for AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_data(self, mock_retry, mock_ticker_class):
        """Should handle empty data result."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.history.return_value = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        result = get_YFin_data_online("AAPL", "2024-01-01", "2024-01-03")

        assert "No data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_uppercases_ticker_symbol(self, mock_retry, mock_ticker_class):
        """Should uppercase ticker symbol."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.history.return_value = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        get_YFin_data_online("aapl", "2024-01-01", "2024-01-03")

        mock_ticker_class.assert_called_once_with("AAPL")

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_includes_header_information(self, mock_retry, mock_ticker_class):
        """Should include header with metadata."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", "2024-01-03", freq="D")
        mock_history = _make_ohlcv_df(dates)
        mock_retry.return_value = mock_history
        mock_ticker.history.return_value = mock_history
        mock_ticker_class.return_value = mock_ticker

        result = get_YFin_data_online("AAPL", "2024-01-01", "2024-01-03")

        assert "# Stock data for AAPL" in result
        assert "# Total records:" in result
        assert "# Data retrieved on:" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_timezone_info(self, mock_retry, mock_ticker_class):
        """Should handle timezone info in index."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", "2024-01-03", freq="D", tz="UTC")
        mock_history = _make_ohlcv_df(dates.tz_localize(None))
        mock_retry.return_value = mock_history
        mock_ticker.history.return_value = mock_history
        mock_ticker_class.return_value = mock_ticker

        result = get_YFin_data_online("AAPL", "2024-01-01", "2024-01-03")

        assert result is not None

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should propagate API errors."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        with pytest.raises(Exception, match="API Error"):
            get_YFin_data_online("AAPL", "2024-01-01", "2024-01-03")

    def test_invalid_start_date_format_raises_error(self):
        """Should raise error for invalid start date format."""
        with pytest.raises(Exception):
            get_YFin_data_online("AAPL", "not-a-date", "2024-01-03")

    def test_invalid_end_date_format_raises_error(self):
        """Should raise error for invalid end date format."""
        with pytest.raises(Exception):
            get_YFin_data_online("AAPL", "2024-01-01", "not-a-date")


# =============================================================================
# Tests for get_stock_stats_indicators_window (y_finance.py)
# =============================================================================

class TestGetStockStatsIndicatorsWindow:
    """Test get_stock_stats_indicators_window() function."""

    @patch("tradingagents.dataflows.y_finance._get_stock_stats_bulk")
    @patch("tradingagents.dataflows.y_finance.get_stockstats_indicator")
    def test_returns_indicator_values(self, mock_indicator, mock_bulk, monkeypatch):
        """Should return indicator values for date window."""
        monkeypatch.setattr(
            "tradingagents.dataflows.y_finance.load_ohlcv",
            lambda *args: _make_ohlcv_df(pd.date_range("2024-01-01", "2024-01-10", freq="D")),
        )
        mock_bulk.return_value = {
            "2024-01-10": "50.5",
            "2024-01-09": "N/A",
            "2024-01-08": "49.8",
        }

        result = get_stock_stats_indicators_window(
            "AAPL", "close_50_sma", "2024-01-10", look_back_days=3
        )

        assert "close_50_sma" in result
        assert "2024-01-10" in result

    @patch("tradingagents.dataflows.y_finance._get_stock_stats_bulk")
    def test_handles_unsupported_indicator(self, mock_bulk):
        """Should raise ValueError for unsupported indicator."""
        mock_bulk.side_effect = ValueError("Indicator not supported")

        with pytest.raises(ValueError, match="not supported"):
            get_stock_stats_indicators_window(
                "AAPL", "invalid_indicator", "2024-01-10", look_back_days=3
            )

    @patch("tradingagents.dataflows.y_finance.get_stockstats_indicator")
    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_handles_bulk_method_failure(self, mock_load, mock_indicator):
        """Should fall back to original method when bulk method fails."""
        mock_load.side_effect = Exception("Bulk method failed")
        mock_indicator.return_value = "50.5"

        result = get_stock_stats_indicators_window(
            "AAPL", "close_50_sma", "2024-01-10", look_back_days=3
        )

        assert "close_50_sma" in result
        mock_indicator.assert_called()

    @patch("tradingagents.dataflows.y_finance._get_stock_stats_bulk")
    @patch("tradingagents.dataflows.y_finance.get_stockstats_indicator")
    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_handles_missing_indicator_values(self, mock_load, mock_indicator, mock_bulk):
        """Should handle N/A values for non-trading days."""
        dates = pd.date_range("2024-01-05", periods=3, freq="D")
        mock_load.return_value = _make_ohlcv_df(dates)
        mock_bulk.return_value = {
            "2024-01-05": "50.5",
            "2024-01-06": "N/A",
            "2024-01-07": "N/A",
        }

        result = get_stock_stats_indicators_window(
            "AAPL", "close_50_sma", "2024-01-07", look_back_days=7
        )

        assert "close_50_sma" in result

    @patch("tradingagents.dataflows.y_finance._get_stock_stats_bulk")
    @patch("tradingagents.dataflows.y_finance.get_stockstats_indicator")
    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_includes_indicator_description(self, mock_load, mock_indicator, mock_bulk):
        """Should include indicator description in result."""
        dates = pd.date_range("2024-01-08", periods=3, freq="D")
        mock_load.return_value = _make_ohlcv_df(dates)
        mock_bulk.return_value = {"2024-01-10": "50.5"}

        result = get_stock_stats_indicators_window(
            "AAPL", "close_50_sma", "2024-01-10", look_back_days=3
        )

        assert "SMA" in result or "medium-term trend" in result


# =============================================================================
# Tests for get_stockstats_indicator (y_finance.py)
# =============================================================================

class TestGetStockstatsIndicator:
    """Test get_stockstats_indicator() function."""

    @patch("tradingagents.dataflows.y_finance.StockstatsUtils.get_stock_stats")
    def test_returns_indicator_value(self, mock_get_stats):
        """Should return indicator value."""
        mock_get_stats.return_value = 50.5

        result = get_stockstats_indicator("AAPL", "rsi", "2024-01-10")

        assert result == "50.5"
        mock_get_stats.assert_called_once()

    @patch("tradingagents.dataflows.y_finance.StockstatsUtils.get_stock_stats")
    def test_handles_error_gracefully(self, mock_get_stats):
        """Should return empty string on error."""
        mock_get_stats.side_effect = Exception("API Error")

        result = get_stockstats_indicator("AAPL", "rsi", "2024-01-10")

        assert result == ""


# =============================================================================
# Tests for get_fundamentals (y_finance.py)
# =============================================================================

class TestGetFundamentals:
    """Test get_fundamentals() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_fundamentals_data(self, mock_retry, mock_ticker_class):
        """Should return fundamentals data for a ticker."""
        mock_ticker = MagicMock()
        mock_retry.return_value = {
            "longName": "Apple Inc.",
            "sector": "Technology",
            "marketCap": 3000000000000,
            "trailingPE": 30.5,
        }
        mock_ticker.info = mock_retry.return_value
        mock_ticker_class.return_value = mock_ticker

        result = get_fundamentals("AAPL")

        assert "Apple Inc." in result
        assert "Technology" in result
        assert "# Company Fundamentals" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_info(self, mock_retry, mock_ticker_class):
        """Should handle empty info result."""
        mock_ticker = MagicMock()
        mock_retry.return_value = None
        mock_ticker.info = None
        mock_ticker_class.return_value = mock_ticker

        result = get_fundamentals("INVALID")

        assert "No fundamentals data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_filters_out_none_values(self, mock_retry, mock_ticker_class):
        """Should filter out None values from output."""
        mock_ticker = MagicMock()
        mock_retry.return_value = {
            "longName": "Test Corp",
            "sector": None,
            "marketCap": None,
        }
        mock_ticker.info = mock_retry.return_value
        mock_ticker_class.return_value = mock_ticker

        result = get_fundamentals("TEST")

        assert "Test Corp" in result
        assert "sector: None" not in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should handle API errors gracefully."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_fundamentals("AAPL")

        assert "Error retrieving fundamentals" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_uppercases_ticker(self, mock_retry, mock_ticker_class):
        """Should uppercase ticker in header."""
        mock_ticker = MagicMock()
        mock_retry.return_value = {"longName": "Test"}
        mock_ticker.info = mock_retry.return_value
        mock_ticker_class.return_value = mock_ticker

        get_fundamentals("test")

        mock_ticker_class.assert_called_once_with("TEST")


# =============================================================================
# Tests for get_balance_sheet (y_finance.py)
# =============================================================================

class TestGetBalanceSheet:
    """Test get_balance_sheet() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_balance_sheet_data(self, mock_retry, mock_ticker_class):
        """Should return balance sheet data."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=4, freq="QE")
        # Financial DataFrames have dates as columns, row labels as index
        mock_df = pd.DataFrame(
            {
                dates[0]: [100.0, 50.0],
                dates[1]: [101.0, 51.0],
                dates[2]: [102.0, 52.0],
                dates[3]: [103.0, 53.0],
            },
            index=["TotalAssets", "TotalLiabilities"],
        )
        mock_retry.return_value = mock_df
        mock_ticker.quarterly_balance_sheet = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_balance_sheet("AAPL", "quarterly")

        assert "Balance Sheet" in result
        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_data(self, mock_retry, mock_ticker_class):
        """Should handle empty balance sheet data."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.quarterly_balance_sheet = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        result = get_balance_sheet("AAPL")

        assert "No balance sheet data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_uses_annual_frequency(self, mock_retry, mock_ticker_class):
        """Should use annual balance sheet when specified."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="YE")
        mock_df = pd.DataFrame(
            {dates[0]: [100.0], dates[1]: [101.0]},
            index=["TotalAssets"],
        )
        mock_retry.return_value = mock_df
        mock_ticker.balance_sheet = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_balance_sheet("AAPL", freq="annual")

        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should handle API errors gracefully."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_balance_sheet("AAPL")

        assert "Error retrieving balance sheet" in result


# =============================================================================
# Tests for get_cashflow (y_finance.py)
# =============================================================================

class TestGetCashflow:
    """Test get_cashflow() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_cashflow_data(self, mock_retry, mock_ticker_class):
        """Should return cash flow data."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=4, freq="QE")
        mock_df = pd.DataFrame(
            {
                dates[0]: [100.0, 50.0, 30.0],
                dates[1]: [101.0, 51.0, 31.0],
                dates[2]: [102.0, 52.0, 32.0],
                dates[3]: [103.0, 53.0, 33.0],
            },
            index=["CashFromOperations", "CashFromInvesting", "NetIncome"],
        )
        mock_retry.return_value = mock_df
        mock_ticker.quarterly_cashflow = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_cashflow("AAPL", "quarterly")

        assert "Cash Flow" in result
        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_data(self, mock_retry, mock_ticker_class):
        """Should handle empty cash flow data."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.quarterly_cashflow = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        result = get_cashflow("AAPL")

        assert "No cash flow data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_uses_annual_frequency(self, mock_retry, mock_ticker_class):
        """Should use annual cash flow when specified."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="YE")
        mock_df = pd.DataFrame(
            {dates[0]: [100.0], dates[1]: [101.0]},
            index=["CashFromOperations"],
        )
        mock_retry.return_value = mock_df
        mock_ticker.cashflow = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_cashflow("AAPL", freq="annual")

        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should handle API errors gracefully."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_cashflow("AAPL")

        assert "Error retrieving cash flow" in result


# =============================================================================
# Tests for get_income_statement (y_finance.py)
# =============================================================================

class TestGetIncomeStatement:
    """Test get_income_statement() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_income_statement_data(self, mock_retry, mock_ticker_class):
        """Should return income statement data."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=4, freq="QE")
        mock_df = pd.DataFrame(
            [[100.0], [101.0], [102.0], [103.0]],
            index=["TotalRevenue", "CostOfRevenue", "GrossProfit", "OperatingIncome"],
        )
        mock_df.columns = dates
        mock_retry.return_value = mock_df
        mock_ticker.quarterly_income_stmt = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_income_statement("AAPL", "quarterly")

        assert "Income Statement" in result
        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_data(self, mock_retry, mock_ticker_class):
        """Should handle empty income statement data."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.quarterly_income_stmt = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        result = get_income_statement("AAPL")

        assert "No income statement data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_uses_annual_frequency(self, mock_retry, mock_ticker_class):
        """Should use annual income statement when specified."""
        mock_ticker = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="YE")
        mock_df = pd.DataFrame(
            [[100.0], [101.0]],
            index=["TotalRevenue", "NetIncome"],
        )
        mock_df.columns = dates
        mock_retry.return_value = mock_df
        mock_ticker.income_stmt = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_income_statement("AAPL", freq="annual")

        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should handle API errors gracefully."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_income_statement("AAPL")

        assert "Error retrieving income statement" in result


# =============================================================================
# Tests for get_insider_transactions (y_finance.py)
# =============================================================================

class TestGetInsiderTransactions:
    """Test get_insider_transactions() function."""

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_returns_insider_transactions(self, mock_retry, mock_ticker_class):
        """Should return insider transactions data."""
        mock_ticker = MagicMock()
        mock_df = pd.DataFrame(
            {"Name": ["John Doe"], "Transaction": ["Buy"], "Shares": [100]}
        )
        mock_retry.return_value = mock_df
        mock_ticker.insider_transactions = mock_df
        mock_ticker_class.return_value = mock_ticker

        result = get_insider_transactions("AAPL")

        assert "Insider Transactions" in result
        assert "AAPL" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_none_data(self, mock_retry, mock_ticker_class):
        """Should handle None data result."""
        mock_ticker = MagicMock()
        mock_retry.return_value = None
        mock_ticker.insider_transactions = None
        mock_ticker_class.return_value = mock_ticker

        result = get_insider_transactions("AAPL")

        assert "No insider transactions data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_empty_data(self, mock_retry, mock_ticker_class):
        """Should handle empty data result."""
        mock_ticker = MagicMock()
        mock_retry.return_value = pd.DataFrame()
        mock_ticker.insider_transactions = pd.DataFrame()
        mock_ticker_class.return_value = mock_ticker

        result = get_insider_transactions("AAPL")

        assert "No insider transactions data found" in result

    @patch("tradingagents.dataflows.y_finance.yf.Ticker")
    @patch("tradingagents.dataflows.y_finance.yf_retry")
    def test_handles_api_error(self, mock_retry, mock_ticker_class):
        """Should handle API errors gracefully."""
        mock_retry.side_effect = Exception("API Error")
        mock_ticker_class.return_value = MagicMock()

        result = get_insider_transactions("AAPL")

        assert "Error retrieving insider transactions" in result


# =============================================================================
# Tests for _get_stock_stats_bulk (y_finance.py)
# =============================================================================

class TestGetStockStatsBulk:
    """Test _get_stock_stats_bulk() function."""

    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_returns_indicator_dict(self, mock_load):
        """Should return dictionary mapping dates to indicator values."""
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")
        mock_df = _make_ohlcv_df(dates)
        mock_load.return_value = mock_df

        result = _get_stock_stats_bulk("AAPL", "rsi", "2024-01-10")

        assert isinstance(result, dict)
        for date_str, value in result.items():
            assert date_str.startswith("2024-01-")

    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_handles_nan_values(self, mock_load):
        """Should handle NaN values by converting to 'N/A' string."""
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")
        mock_df = _make_ohlcv_df(dates)
        mock_load.return_value = mock_df

        result = _get_stock_stats_bulk("AAPL", "macd", "2024-01-10")

        assert isinstance(result, dict)

    @patch("tradingagents.dataflows.y_finance.load_ohlcv")
    def test_formats_values_as_strings(self, mock_load):
        """Should format all indicator values as strings."""
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")
        mock_df = _make_ohlcv_df(dates)
        mock_load.return_value = mock_df

        result = _get_stock_stats_bulk("AAPL", "rsi", "2024-01-10")

        for value in result.values():
            assert isinstance(value, str)
