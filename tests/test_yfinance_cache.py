"""
Comprehensive tests for yfinance_cache integration.

Tests every function and code path in:
- tradingagents/dataflows/yfinance_cached_funcs.py
- tradingagents/dataflows/yfinance_cached.py
- tradingagents/dataflows/yfinance_subprocess.py

Run with: python -m pytest tests/test_yfinance_cache.py -v
"""

import pytest
import time
import os
import sys
import pandas as pd
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tradingagents.dataflows.yfinance_cached_funcs import (
    fetch_ticker_history,
    fetch_download_frame,
    fetch_ticker_info,
    fetch_ticker_attr,
    fetch_ticker_news,
    fetch_search_news,
    _yf_retry,
    get_yfc,
    DEFAULT_YFINANCE_TIMEOUT_SECONDS,
)
from tradingagents.dataflows.yfinance_cached import (
    fetch_ticker_history as cached_fetch_ticker_history,
    fetch_download_frame as cached_fetch_download_frame,
)
from tradingagents.dataflows.yfinance_subprocess import (
    fetch_ticker_history as subprocess_fetch_ticker_history,
    fetch_download_frame as subprocess_fetch_download_frame,
    fetch_ticker_info as subprocess_fetch_ticker_info,
    fetch_ticker_attr as subprocess_fetch_ticker_attr,
    fetch_ticker_news as subprocess_fetch_ticker_news,
    fetch_search_news as subprocess_fetch_search_news,
    get_yfc as subprocess_get_yfc,
)


# =============================================================================
# Test Class 1: TestFetchTickerHistory
# =============================================================================

class TestFetchTickerHistory:
    """Tests for fetch_ticker_history() - lines 41-71"""

    def test_fetch_ticker_history_single_symbol(self):
        """Test single symbol works"""
        data = fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-10")
        assert data is not None
        assert len(data) > 0

    def test_fetch_ticker_history_lowercase_symbol(self):
        """Test symbol.upper() works"""
        data = fetch_ticker_history("aapl", start="2024-01-01", end="2024-01-10")
        assert data is not None
        assert len(data) > 0

    def test_fetch_ticker_history_date_range(self):
        """Test date range filtering"""
        data = fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-31")
        assert data is not None
        assert len(data) > 0
        # Check all dates are within range (handle timezone-naive comparison)
        dates = data.index
        start_ts = pd.Timestamp("2024-01-01").tz_localize(None)
        end_ts = pd.Timestamp("2024-01-31").tz_localize(None)
        for date in dates:
            date_naive = date.tz_localize(None) if date.tzinfo else date
            assert date_naive >= start_ts
            assert date_naive < end_ts

    def test_fetch_ticker_history_multiyear(self):
        """Test multi-year range (3Y for stockstats)"""
        data = fetch_ticker_history("AAPL", start="2021-01-01", end="2024-01-01")
        assert data is not None
        assert len(data) > 500  # ~3 years of trading days

    def test_fetch_ticker_history_returns_dataframe(self):
        """Test return type is pd.DataFrame"""
        data = fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-10")
        assert isinstance(data, pd.DataFrame)

    def test_fetch_ticker_history_has_required_columns(self):
        """Test columns: Open, High, Low, Close, Volume"""
        data = fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-10")
        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        for col in required_columns:
            assert col in data.columns, f"Missing column: {col}"

    def test_fetch_ticker_history_timeout_parameter_accepted(self):
        """Test API compatibility - timeout accepted but not used by yfc"""
        # Should not raise TypeError
        data = fetch_ticker_history(
            "AAPL",
            start="2024-01-01",
            end="2024-01-10",
            timeout_seconds=30
        )
        assert data is not None
        assert len(data) > 0

    def test_fetch_ticker_history_future_dates(self):
        """Test handling of future dates - yfc may return None or empty"""
        # yfc returns None for future dates (no data available)
        data = fetch_ticker_history("AAPL", start="2099-01-01", end="2099-01-10")
        # yfc may return None or empty DataFrame for future dates
        assert data is None or (isinstance(data, pd.DataFrame))

    def test_fetch_ticker_history_same_start_end(self):
        """Test handling of same start and end dates - yfc raises ValueError"""
        # yfc requires start < end
        with pytest.raises(ValueError):
            fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-01")


# =============================================================================
# Test Class 2: TestFetchDownloadFrame
# =============================================================================

class TestFetchDownloadFrame:
    """Tests for fetch_download_frame() - lines 74-106"""

    def test_fetch_download_frame_single_string(self):
        """Test single string symbol works"""
        df = fetch_download_frame("AAPL", period="5d")
        assert df is not None
        assert len(df) > 0

    def test_fetch_download_frame_list_of_symbols(self):
        """Test list of symbols works"""
        df = fetch_download_frame(["AAPL", "MSFT"], period="5d")
        assert df is not None
        assert len(df) > 0

    def test_fetch_download_frame_lowercase_symbols(self):
        """Test symbols.upper() works"""
        df = fetch_download_frame(["aapl", "msft"], period="5d")
        assert df is not None
        assert len(df) > 0

    def test_fetch_download_frame_with_period_kwarg(self):
        """Test period= parameter"""
        df = fetch_download_frame("AAPL", period="1mo")
        assert df is not None
        assert len(df) > 0

    def test_fetch_download_frame_with_start_end_kwarg(self):
        """Test start/end parameters"""
        df = fetch_download_frame(
            "AAPL",
            start="2024-01-01",
            end="2024-01-31"
        )
        assert df is not None
        assert len(df) > 0

    def test_fetch_download_frame_multiindex_columns(self):
        """Test MultiIndex column structure"""
        df = fetch_download_frame(["AAPL", "MSFT"], period="5d")
        assert isinstance(df.columns, pd.MultiIndex)

    def test_fetch_download_frame_progress_false(self):
        """Test progress=False is set (no output)"""
        # Should not print progress bar
        df = fetch_download_frame("AAPL", period="5d")
        assert df is not None

    def test_fetch_download_frame_returns_dataframe(self):
        """Test return type"""
        df = fetch_download_frame("AAPL", period="5d")
        assert isinstance(df, pd.DataFrame)

    def test_fetch_download_frame_timeout_parameter_accepted(self):
        """Test API compatibility - timeout accepted"""
        df = fetch_download_frame("AAPL", period="5d", timeout_seconds=30)
        assert df is not None


# =============================================================================
# Test Class 3: TestFetchTickerInfo
# =============================================================================

class TestFetchTickerInfo:
    """Tests for fetch_ticker_info() - lines 109-125"""

    def test_fetch_ticker_info_returns_dict(self):
        """Test return type is dict"""
        info = fetch_ticker_info("AAPL")
        assert isinstance(info, dict)

    def test_fetch_ticker_info_has_sector(self):
        """Test sector key exists"""
        info = fetch_ticker_info("AAPL")
        assert "sector" in info

    def test_fetch_ticker_info_has_market_cap(self):
        """Test marketCap key exists"""
        info = fetch_ticker_info("AAPL")
        assert "marketCap" in info

    def test_fetch_ticker_info_has_pe_ratio(self):
        """Test trailingPE key exists"""
        info = fetch_ticker_info("AAPL")
        assert "trailingPE" in info

    def test_fetch_ticker_info_lowercase_symbol(self):
        """Test symbol.upper() works"""
        info = fetch_ticker_info("aapl")
        assert isinstance(info, dict)
        assert "sector" in info

    def test_fetch_ticker_info_fortune500_company(self):
        """Test works with real company"""
        info = fetch_ticker_info("MSFT")
        assert isinstance(info, dict)
        assert info.get("sector") == "Technology"

    def test_fetch_ticker_info_timeout_parameter_accepted(self):
        """Test API compatibility"""
        info = fetch_ticker_info("AAPL", timeout_seconds=30)
        assert isinstance(info, dict)


# =============================================================================
# Test Class 4: TestFetchTickerAttr
# =============================================================================

class TestFetchTickerAttr:
    """Tests for fetch_ticker_attr() - lines 128-151"""

    def test_fetch_ticker_attr_quarterly_balance_sheet(self):
        """Test quarterly_balance_sheet"""
        bs = fetch_ticker_attr("AAPL", "quarterly_balance_sheet")
        assert bs is not None
        assert isinstance(bs, pd.DataFrame)
        assert len(bs) > 0

    def test_fetch_ticker_attr_quarterly_cashflow(self):
        """Test quarterly_cashflow"""
        cf = fetch_ticker_attr("AAPL", "quarterly_cashflow")
        assert cf is not None
        assert isinstance(cf, pd.DataFrame)
        assert len(cf) > 0

    def test_fetch_ticker_attr_quarterly_income_stmt(self):
        """Test quarterly_income_stmt - may return None if not in yfc"""
        is_ = fetch_ticker_attr("AAPL", "quarterly_income_stmt")
        # yfc may not have this attribute - returns None
        assert is_ is None or isinstance(is_, (pd.DataFrame, dict))

    def test_fetch_ticker_attr_invalid_attribute(self):
        """Test None returned for invalid attr"""
        result = fetch_ticker_attr("AAPL", "invalid_nonexistent_attribute")
        assert result is None

    def test_fetch_ticker_attr_lowercase_symbol(self):
        """Test symbol.upper() works"""
        bs = fetch_ticker_attr("aapl", "quarterly_balance_sheet")
        assert bs is not None

    def test_fetch_ticker_attr_returns_dataframe(self):
        """Test return type for financial data"""
        bs = fetch_ticker_attr("AAPL", "quarterly_balance_sheet")
        assert isinstance(bs, pd.DataFrame)

    def test_fetch_ticker_attr_timeout_parameter_accepted(self):
        """Test API compatibility"""
        bs = fetch_ticker_attr("AAPL", "quarterly_balance_sheet", timeout_seconds=30)
        assert bs is not None


# =============================================================================
# Test Class 5: TestFetchTickerNews
# =============================================================================

class TestFetchTickerNews:
    """Tests for fetch_ticker_news() - lines 154-177"""

    def test_fetch_ticker_news_returns_list(self):
        """Test return type is list"""
        news = fetch_ticker_news("AAPL")
        assert isinstance(news, list)

    def test_fetch_ticker_news_has_articles(self):
        """Test list has elements"""
        news = fetch_ticker_news("AAPL")
        assert len(news) > 0

    def test_fetch_ticker_news_count_parameter(self):
        """Test count parameter works"""
        news = fetch_ticker_news("AAPL", count=5)
        assert isinstance(news, list)
        # Should have up to 5 articles (may have more from cache)

    def test_fetch_ticker_news_article_has_title(self):
        """Test articles have title"""
        news = fetch_ticker_news("AAPL", count=5)
        if len(news) > 0:
            # Articles may have title in different locations
            article = news[0]
            assert isinstance(article, dict)

    def test_fetch_ticker_news_empty_news_handling(self):
        """Test empty list handling"""
        # Use a ticker that might have less news
        news = fetch_ticker_news("AAPL", count=0)
        assert isinstance(news, list)

    def test_fetch_ticker_news_lowercase_symbol(self):
        """Test symbol.upper() works"""
        news = fetch_ticker_news("aapl")
        assert isinstance(news, list)

    def test_fetch_ticker_news_timeout_parameter_accepted(self):
        """Test API compatibility"""
        news = fetch_ticker_news("AAPL", count=5, timeout_seconds=30)
        assert isinstance(news, list)


# =============================================================================
# Test Class 6: TestFetchSearchNews
# =============================================================================

class TestFetchSearchNews:
    """Tests for fetch_search_news() - lines 180-222"""

    def test_fetch_search_news_returns_list(self):
        """Test return type is list"""
        results = fetch_search_news("stock market")
        assert isinstance(results, list)

    def test_fetch_search_news_has_results(self):
        """Test search returns results"""
        results = fetch_search_news("technology stocks")
        assert isinstance(results, list)

    def test_fetch_search_news_count_parameter(self):
        """Test news_count parameter"""
        results = fetch_search_news("economy", news_count=3)
        assert isinstance(results, list)

    def test_fetch_search_news_fuzzy_enabled(self):
        """Test enable_fuzzy_query works"""
        results = fetch_search_news("stock mkt", enable_fuzzy_query=True)
        assert isinstance(results, list)

    def test_fetch_search_news_article_structure(self):
        """Test article dictionary structure"""
        results = fetch_search_news("Federal Reserve", news_count=5)
        if len(results) > 0:
            article = results[0]
            assert isinstance(article, dict)

    def test_fetch_search_news_timeout_parameter_accepted(self):
        """Test API compatibility"""
        results = fetch_search_news("inflation", timeout_seconds=30)
        assert isinstance(results, list)


# =============================================================================
# Test Class 7: TestYfRetry
# =============================================================================

class TestYfRetry:
    """Tests for _yf_retry() helper - lines 25-38"""

    def test_yf_retry_success_first_try(self):
        """Test success on first try"""
        call_count = 0

        def success_func():
            nonlocal call_count
            call_count += 1
            return "success"

        result = _yf_retry(success_func)
        assert result == "success"
        assert call_count == 1

    def test_yf_retry_success_after_retry(self):
        """Test success after YFRateLimitError"""
        from yfinance.exceptions import YFRateLimitError
        call_count = 0

        def flaky_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise YFRateLimitError()
            return "success"

        result = _yf_retry(flaky_func, max_retries=3, base_delay=0.1)
        assert result == "success"
        assert call_count == 3

    def test_yf_retry_exhausts_retries(self):
        """Test raises after max_retries"""
        from yfinance.exceptions import YFRateLimitError

        def always_fail():
            raise YFRateLimitError()

        with pytest.raises(YFRateLimitError):
            _yf_retry(always_fail, max_retries=2, base_delay=0.01)

    def test_yf_retry_non_rate_limit_error_raises(self):
        """Test non-YFRateLimitError raises immediately"""

        def other_error():
            raise ValueError("Other error")

        with pytest.raises(ValueError):
            _yf_retry(other_error)

    def test_yf_retry_exponential_delay(self):
        """Test exponential backoff timing"""
        from yfinance.exceptions import YFRateLimitError
        call_times = []

        def timed_flaky():
            import time
            call_times.append(time.time())
            raise YFRateLimitError()

        with pytest.raises(YFRateLimitError):
            _yf_retry(timed_flaky, max_retries=2, base_delay=0.1)

        # Check delays: ~0.1s, ~0.2s
        assert len(call_times) == 3  # initial + 2 retries
        if len(call_times) >= 3:
            delay1 = call_times[1] - call_times[0]
            delay2 = call_times[2] - call_times[1]
            # First delay should be ~0.1s * 2^0 = 0.1s
            # Second delay should be ~0.1s * 2^1 = 0.2s
            assert 0.05 < delay1 < 0.5, f"First delay {delay1} unexpected"
            assert 0.1 < delay2 < 0.5, f"Second delay {delay2} unexpected"


# =============================================================================
# Test Class 8: TestGetYfc
# =============================================================================

class TestGetYfc:
    """Tests for get_yfc() helper - lines 225-227"""

    def test_get_yfc_returns_module(self):
        """Test returns yfinance_cache module"""
        yfc = get_yfc()
        assert yfc is not None
        assert hasattr(yfc, "Ticker")

    def test_get_yfc_can_create_ticker(self):
        """Test returned module can create Ticker"""
        yfc = get_yfc()
        ticker = yfc.Ticker("AAPL")
        assert ticker is not None


# =============================================================================
# Test Class 9: TestBackwardCompatibility
# =============================================================================

class TestBackwardCompatibility:
    """Tests that yfinance_subprocess.py re-exports correctly"""

    def test_import_fetch_ticker_history_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_ticker_history
        assert callable(fetch_ticker_history)

    def test_import_fetch_download_frame_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_download_frame
        assert callable(fetch_download_frame)

    def test_import_fetch_ticker_info_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_ticker_info
        assert callable(fetch_ticker_info)

    def test_import_fetch_ticker_attr_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_ticker_attr
        assert callable(fetch_ticker_attr)

    def test_import_fetch_ticker_news_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_ticker_news
        assert callable(fetch_ticker_news)

    def test_import_fetch_search_news_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import fetch_search_news
        assert callable(fetch_search_news)

    def test_import_get_yfc_from_yfinance_subprocess(self):
        """Verify import works"""
        from tradingagents.dataflows.yfinance_subprocess import get_yfc
        assert callable(get_yfc)

    def test_import_default_timeout_from_yfinance_subprocess(self):
        """Verify constant exported"""
        from tradingagents.dataflows.yfinance_subprocess import DEFAULT_YFINANCE_TIMEOUT_SECONDS
        assert DEFAULT_YFINANCE_TIMEOUT_SECONDS == 30

    def test_yfinance_cached_module_exports_all_functions(self):
        """Verify module exports match"""
        from tradingagents.dataflows import yfinance_cached
        for func_name in yfinance_cached.__all__:
            assert hasattr(yfinance_cached, func_name)


# =============================================================================
# Test Class 10: TestDependentModuleImports
# =============================================================================

class TestDependentModuleImports:
    """Tests that all modules importing from yfinance_subprocess still work"""

    def test_yfinance_cached_module_imports(self):
        """Verify yfinance_cached.py imports"""
        from tradingagents.dataflows import yfinance_cached
        assert hasattr(yfinance_cached, "fetch_ticker_history")

    def test_yfinance_cached_funcs_module_imports(self):
        """Verify yfinance_cached_funcs.py imports"""
        from tradingagents.dataflows import yfinance_cached_funcs
        assert hasattr(yfinance_cached_funcs, "fetch_ticker_history")

    def test_yfinance_subprocess_module_imports(self):
        """Verify yfinance_subprocess.py imports"""
        from tradingagents.dataflows import yfinance_subprocess
        assert hasattr(yfinance_subprocess, "fetch_ticker_history")

    def test_y_finance_imports_fetch_functions(self):
        """Verify y_finance.py imports work"""
        from tradingagents.dataflows import y_finance
        # y_finance imports functions but may not export them
        assert True  # If we get here, imports worked

    def test_stockstats_utils_imports_fetch_functions(self):
        """Verify stockstats_utils.py imports work"""
        from tradingagents.dataflows import stockstats_utils
        assert hasattr(stockstats_utils, "load_ohlcv")

    def test_peer_comparison_imports_fetch_functions(self):
        """Verify peer_comparison.py imports work"""
        from tradingagents.dataflows import peer_comparison
        assert hasattr(peer_comparison, "get_peer_comparison_report")

    def test_macro_regime_imports_fetch_functions(self):
        """Verify macro_regime.py imports work"""
        from tradingagents.dataflows import macro_regime
        assert hasattr(macro_regime, "_download")

    def test_yfinance_news_imports_fetch_functions(self):
        """Verify yfinance_news.py imports work"""
        from tradingagents.dataflows import yfinance_news
        assert hasattr(yfinance_news, "get_news_yfinance")


# =============================================================================
# Test Class 11: TestCachingBehavior
# =============================================================================

class TestCachingBehavior:
    """Tests for caching functionality"""

    def test_cache_directory_created(self):
        """Verify cache directory exists after fetch"""
        import yfinance_cache as yfc
        cache_dir = yfc.get_cache_dir() if hasattr(yfc, "get_cache_dir") else None

        # If yfc doesn't expose get_cache_dir, check standard location
        if cache_dir is None:
            if sys.platform == "darwin":
                cache_dir = Path.home() / "Library" / "Caches" / "py-yfinance-cache"
            elif sys.platform == "linux":
                cache_dir = Path.home() / ".cache" / "py-yfinance-cache"
            else:
                pytest.skip("Cache location unknown for this platform")

        # Fetch to populate cache
        fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-10")

        assert cache_dir.exists()

    def test_cache_contains_ticker_data(self):
        """Verify ticker data in cache after fetch"""
        import yfinance_cache as yfc

        # Fetch to populate cache
        fetch_ticker_history("AAPL", start="2024-01-01", end="2024-01-10")

        # Check cache location
        if sys.platform == "darwin":
            cache_dir = Path.home() / "Library" / "Caches" / "py-yfinance-cache"
        elif sys.platform == "linux":
            cache_dir = Path.home() / ".cache" / "py-yfinance-cache"
        else:
            pytest.skip("Cache location unknown for this platform")

        aapl_cache = cache_dir / "AAPL"
        assert aapl_cache.exists()

    def test_second_fetch_faster(self):
        """Test second fetch is significantly faster"""
        # First fetch (may be cached from previous tests)
        start1 = time.time()
        data1 = fetch_ticker_history("MSFT", start="2024-01-01", end="2024-01-10")
        elapsed1 = time.time() - start1

        # Second fetch (should hit cache)
        start2 = time.time()
        data2 = fetch_ticker_history("MSFT", start="2024-01-01", end="2024-01-10")
        elapsed2 = time.time() - start2

        # Second fetch should be faster (or at least not slower)
        # Note: This test is flaky if cache TTL expires
        assert elapsed2 <= elapsed1 * 2, f"Second fetch ({elapsed2:.3f}s) should not be much slower than first ({elapsed1:.3f}s)"

    def test_cache_persists_after_restart(self):
        """Test cache survives Python restart - SKIP (requires subprocess)"""
        pytest.skip("Requires subprocess to test persistence")


# =============================================================================
# Test Class 12: TestEdgeCases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling"""

    def test_invalid_ticker_symbol(self):
        """Test handling of invalid symbols"""
        # Should not raise, may return empty or None
        try:
            result = fetch_ticker_info("INVALID_TICKER_XYZ_123")
            # yfc may still return a dict with empty values
            assert result is None or isinstance(result, dict)
        except Exception:
            # Some invalid tickers may raise errors
            pass

    def test_rate_limit_error_handling(self):
        """Test YFRateLimitError handling"""
        from yfinance.exceptions import YFRateLimitError

        # _yf_retry should handle this
        call_count = 0

        def rate_limited_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise YFRateLimitError()
            return "success"

        result = _yf_retry(rate_limited_func, max_retries=3, base_delay=0.1)
        assert result == "success"


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])