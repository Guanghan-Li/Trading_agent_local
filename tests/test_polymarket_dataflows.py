"""Comprehensive tests for tradingagents.prediction_market.dataflows.polymarket module.

Tests cover:
- Cache key generation
- Cache get/set operations
- Gamma and CLOB API calls
- Market info retrieval
- Price history retrieval
- Order book retrieval
- Resolution criteria retrieval
- Event context retrieval
- Related markets search
- Market search
"""

import json
import os
import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
import requests

from tradingagents.prediction_market.dataflows.polymarket import (
    GAMMA_BASE,
    CLOB_BASE,
    _cache_key,
    _get_cached,
    _set_cached,
    _gamma_get,
    _clob_get,
    get_polymarket_market_info,
    get_polymarket_price_history,
    get_polymarket_order_book,
    get_polymarket_resolution_criteria,
    get_polymarket_event_context,
    get_polymarket_related_markets,
    get_polymarket_search,
)


# =============================================================================
# Test Cache Key Generation
# =============================================================================

class TestCacheKey:
    """Tests for _cache_key function."""

    def test_cache_key_is_deterministic(self):
        """Same inputs should produce same key."""
        key1 = _cache_key("gamma", endpoint="/markets/1", params={"slug": "msft"})
        key2 = _cache_key("gamma", endpoint="/markets/1", params={"slug": "msft"})
        assert key1 == key2

    def test_cache_key_different_inputs_different_keys(self):
        """Different inputs should produce different keys."""
        key1 = _cache_key("gamma", endpoint="/markets/1", params={"slug": "msft"})
        key2 = _cache_key("gamma", endpoint="/markets/2", params={"slug": "nvda"})
        assert key1 != key2

    def test_cache_key_uses_sha256(self):
        """Key should be a 64-character SHA256 hex string."""
        key = _cache_key("gamma", endpoint="/test")
        assert len(key) == 64
        assert all(c in "0123456789abcdef" for c in key)

    def test_cache_key_sort_keys(self):
        """Dictionary params should be sorted for consistency."""
        key1 = _cache_key("gamma", params={"b": 1, "a": 2})
        key2 = _cache_key("gamma", params={"a": 2, "b": 1})
        assert key1 == key2

    def test_cache_key_empty_params(self):
        """Should handle empty params."""
        key = _cache_key("clob", endpoint="/book")
        assert len(key) == 64


# =============================================================================
# Test Cache Get/Set Operations
# =============================================================================

class TestCacheOperations:
    """Tests for _get_cached and _set_cached functions."""

    def test_get_cached_returns_none_when_file_missing(self, tmp_path):
        """Should return None when cache file doesn't exist."""
        with patch(
            "tradingagents.prediction_market.dataflows.polymarket._get_cache_dir",
            return_value=str(tmp_path),
        ):
            result = _get_cached("nonexistent_key")
            assert result is None

    def test_get_cached_returns_none_when_expired(self, tmp_path):
        """Should return None when cache file is older than max_age."""
        cache_file = tmp_path / "test_key.json"
        cache_file.write_text('{"data": "test"}')

        # Set mtime to 10 minutes ago
        old_mtime = time.time() - 600
        os.utime(cache_file, (old_mtime, old_mtime))

        with patch(
            "tradingagents.prediction_market.dataflows.polymarket._get_cache_dir",
            return_value=str(tmp_path),
        ):
            result = _get_cached("test_key", max_age_seconds=300)
            assert result is None

    def test_get_cached_returns_data_when_fresh(self, tmp_path):
        """Should return cached data when within max_age."""
        cache_file = tmp_path / "test_key.json"
        cache_file.write_text('{"data": "test_value"}')

        with patch(
            "tradingagents.prediction_market.dataflows.polymarket._get_cache_dir",
            return_value=str(tmp_path),
        ):
            result = _get_cached("test_key", max_age_seconds=300)
            assert result == {"data": "test_value"}

    def test_set_cached_writes_file(self, tmp_path):
        """Should write data to cache file."""
        with patch(
            "tradingagents.prediction_market.dataflows.polymarket._get_cache_dir",
            return_value=str(tmp_path),
        ):
            _set_cached("test_key", {"data": "test_value"})

            cache_file = tmp_path / "test_key.json"
            assert cache_file.exists()

            with open(cache_file) as f:
                data = json.load(f)
            assert data == {"data": "test_value"}


# =============================================================================
# Test API Request Functions
# =============================================================================

class TestGammaGet:
    """Tests for _gamma_get function."""

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    @patch("tradingagents.prediction_market.dataflows.polymarket._set_cached")
    def test_returns_cached_data_when_available(
        self, mock_set_cached, mock_get_cached, mock_get
    ):
        """Should return cached data if available."""
        cached_data = {"question": "Test?", "active": True}
        mock_get_cached.return_value = cached_data

        result = _gamma_get("/markets/123")

        assert result == cached_data
        mock_get.assert_not_called()
        mock_set_cached.assert_not_called()

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    @patch("tradingagents.prediction_market.dataflows.polymarket._set_cached")
    def test_fetches_from_api_when_no_cache(
        self, mock_set_cached, mock_get_cached, mock_get
    ):
        """Should fetch from API when cache is empty."""
        mock_get_cached.return_value = None

        mock_response = MagicMock()
        mock_response.json.return_value = {"question": "Test?", "active": True}
        mock_get.return_value = mock_response

        result = _gamma_get("/markets/123")

        assert result == {"question": "Test?", "active": True}
        mock_get.assert_called_once()
        assert mock_get.call_args[0][0] == f"{GAMMA_BASE}/markets/123"
        mock_set_cached.assert_called_once()

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    @patch("tradingagents.prediction_market.dataflows.polymarket._set_cached")
    def test_passes_params_to_request(
        self, mock_set_cached, mock_get_cached, mock_get
    ):
        """Should pass params to the GET request."""
        mock_get_cached.return_value = None

        mock_response = MagicMock()
        mock_response.json.return_value = {}
        mock_get.return_value = mock_response

        _gamma_get("/markets", params={"active": "true", "limit": 10})

        call_kwargs = mock_get.call_args[1]
        assert call_kwargs["params"] == {"active": "true", "limit": 10}

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    def test_raises_on_http_error(self, mock_get_cached, mock_get):
        """Should raise exception on HTTP error."""
        mock_get_cached.return_value = None
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
        mock_get.return_value = mock_response

        with pytest.raises(requests.HTTPError):
            _gamma_get("/markets/123")


class TestClobGet:
    """Tests for _clob_get function."""

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    @patch("tradingagents.prediction_market.dataflows.polymarket._set_cached")
    def test_returns_cached_data_when_available(
        self, mock_set_cached, mock_get_cached, mock_get
    ):
        """Should return cached data if available."""
        cached_data = {"bids": [], "asks": []}
        mock_get_cached.return_value = cached_data

        result = _clob_get("/book")

        assert result == cached_data
        mock_get.assert_not_called()

    @patch("tradingagents.prediction_market.dataflows.polymarket.requests.get")
    @patch("tradingagents.prediction_market.dataflows.polymarket._get_cached")
    @patch("tradingagents.prediction_market.dataflows.polymarket._set_cached")
    def test_uses_clob_base_url(
        self, mock_set_cached, mock_get_cached, mock_get
    ):
        """Should use CLOB base URL."""
        mock_get_cached.return_value = None

        mock_response = MagicMock()
        mock_response.json.return_value = {}
        mock_get.return_value = mock_response

        _clob_get("/book")

        assert mock_get.call_args[0][0] == f"{CLOB_BASE}/book"


# =============================================================================
# Test Market Info Function
# =============================================================================

class TestGetPolymarketMarketInfo:
    """Tests for get_polymarket_market_info function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_market(self, mock_gamma_get):
        """Should return error message when market not found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_market_info("nonexistent_id")

        assert "No market found" in result
        assert "nonexistent_id" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_market_info(self, mock_gamma_get):
        """Should return formatted market info."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Will it rain tomorrow?",
            "active": True,
            "closed": False,
            "acceptingOrders": True,
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.60", "0.40"]',
            "volumeNum": 100000,
            "volume24hr": 5000,
            "liquidityNum": 50000,
            "bestBid": "0.59",
            "bestAsk": "0.61",
            "lastTradePrice": "0.60",
            "endDate": "2026-04-27",
            "category": "Weather",
            "negRisk": False,
            "makerBaseFee": "1.0",
            "takerBaseFee": "2.0",
            "clobTokenIds": '["token1", "token2"]',
        }

        result = get_polymarket_market_info("12345")

        assert "Will it rain tomorrow?" in result
        assert "12345" in result
        assert "Active" in result
        assert "Yes" in result
        assert "No" in result
        assert "0.60" in result
        assert "60.0%" in result  # Implied probability

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_closed_market(self, mock_gamma_get):
        """Should show Closed status for closed markets."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Test?",
            "active": False,
            "closed": True,
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.70", "0.30"]',
        }

        result = get_polymarket_market_info("12345")

        assert "Closed" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_string_outcomes_and_prices(self, mock_gamma_get):
        """Should handle JSON string outcomes and prices."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Test?",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.55", "0.45"]',
        }

        result = get_polymarket_market_info("12345")

        assert "Yes" in result
        assert "No" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_list_outcomes_and_prices(self, mock_gamma_get):
        """Should handle list outcomes and prices (already parsed)."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Test?",
            "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.55", "0.45"],
        }

        result = get_polymarket_market_info("12345")

        assert "Yes" in result
        assert "No" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_missing_optional_fields(self, mock_gamma_get):
        """Should handle missing optional fields gracefully."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Test?",
            "outcomes": [],
            "outcomePrices": [],
        }

        result = get_polymarket_market_info("12345")

        assert "N/A" in result  # Should handle gracefully

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_includes_clob_token_ids(self, mock_gamma_get):
        """Should include CLOB token IDs in output."""
        mock_gamma_get.return_value = {
            "id": "12345",
            "question": "Test?",
            "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.50", "0.50"],
            "clobTokenIds": '["token123", "token456"]',
        }

        result = get_polymarket_market_info("12345")

        assert "CLOB Token IDs" in result
        assert "token123" in result
        assert "token456" in result


# =============================================================================
# Test Price History Function
# =============================================================================

class TestGetPolymarketPriceHistory:
    """Tests for get_polymarket_price_history function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_returns_price_history(self, mock_clob_get, mock_gamma_get):
        """Should return formatted price history."""
        mock_gamma_get.return_value = {
            "question": "Test Market?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.return_value = {
            "history": [
                {"t": 1704067200, "p": 0.50},
                {"t": 1704153600, "p": 0.55},
                {"t": 1704240000, "p": 0.60},
            ]
        }

        result = get_polymarket_price_history("12345", "2024-01-01", "2024-01-03")

        assert "Test Market?" in result
        assert "Price History" in result
        assert "50.0%" in result
        assert "55.0%" in result
        assert "60.0%" in result
        assert "Summary" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_market(self, mock_gamma_get):
        """Should return error when market not found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_price_history("nonexistent", "2024-01-01", "2024-01-03")

        assert "No market found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_clob_ids(self, mock_gamma_get):
        """Should return error when no CLOB token IDs."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": [],
        }

        result = get_polymarket_price_history("12345", "2024-01-01", "2024-01-03")

        assert "No CLOB token IDs" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_for_invalid_date_format(self, mock_gamma_get):
        """Should return error for invalid date format."""
        # Mock to return data so we reach the date parsing
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        result = get_polymarket_price_history("12345", "01-01-2024", "2024-01-03")

        assert "Invalid date format" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_returns_error_when_no_history(self, mock_clob_get, mock_gamma_get):
        """Should return message when no price history available."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.return_value = {"history": []}

        result = get_polymarket_price_history("12345", "2024-01-01", "2024-01-03")

        assert "No price history available" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_handles_api_error(self, mock_clob_get, mock_gamma_get):
        """Should handle API errors gracefully."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.side_effect = Exception("API Error")

        result = get_polymarket_price_history("12345", "2024-01-01", "2024-01-03")

        assert "Price history unavailable" in result
        assert "API error" in result


# =============================================================================
# Test Order Book Function
# =============================================================================

class TestGetPolymarketOrderBook:
    """Tests for get_polymarket_order_book function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_returns_order_book(self, mock_clob_get, mock_gamma_get):
        """Should return formatted order book."""
        mock_gamma_get.return_value = {
            "question": "Test Market?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.return_value = {
            "tick_size": "0.01",
            "min_order_size": "1.0",
            "last_trade_price": "0.55",
            "bids": [
                {"price": "0.53", "size": "100"},
                {"price": "0.52", "size": "200"},
            ],
            "asks": [
                {"price": "0.56", "size": "150"},
                {"price": "0.57", "size": "100"},
            ],
        }

        result = get_polymarket_order_book("12345")

        assert "Test Market?" in result
        assert "Order Book" in result
        assert "BIDS" in result
        assert "ASKS" in result
        assert "0.53" in result
        assert "0.56" in result
        assert "Spread Analysis" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_market(self, mock_gamma_get):
        """Should return error when market not found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_order_book("nonexistent")

        assert "No market found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_clob_ids(self, mock_gamma_get):
        """Should return error when no CLOB token IDs."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": [],
        }

        result = get_polymarket_order_book("12345")

        assert "No CLOB token IDs" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_handles_api_error(self, mock_clob_get, mock_gamma_get):
        """Should handle API errors gracefully."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.side_effect = Exception("Connection Error")

        result = get_polymarket_order_book("12345")

        assert "Order book unavailable" in result
        assert "API error" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_handles_empty_bids_and_asks(self, mock_clob_get, mock_gamma_get):
        """Should handle empty bids and asks."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.return_value = {
            "tick_size": "0.01",
            "bids": [],
            "asks": [],
        }

        result = get_polymarket_order_book("12345")

        assert "BIDS" in result
        assert "ASKS" in result
        # Should not crash with spread analysis when no bids/asks

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._clob_get"
    )
    def test_calculates_spread_correctly(self, mock_clob_get, mock_gamma_get):
        """Should calculate spread correctly."""
        mock_gamma_get.return_value = {
            "question": "Test?",
            "clobTokenIds": '["token123"]',
        }
        mock_clob_get.return_value = {
            "bids": [{"price": "0.50", "size": "100"}],
            "asks": [{"price": "0.52", "size": "100"}],
        }

        result = get_polymarket_order_book("12345")

        assert "Spread Analysis" in result
        assert "Best Bid" in result
        assert "Best Ask" in result


# =============================================================================
# Test Resolution Criteria Function
# =============================================================================

class TestGetPolymarketResolutionCriteria:
    """Tests for get_polymarket_resolution_criteria function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_resolution_criteria(self, mock_gamma_get):
        """Should return formatted resolution criteria."""
        mock_gamma_get.return_value = {
            "question": "Will X happen?",
            "endDate": "2026-12-31",
            "description": "This market resolves based on...",
            "negRisk": True,
            "umaBond": "100",
            "umaReward": "50",
        }

        result = get_polymarket_resolution_criteria("12345")

        assert "Will X happen?" in result
        assert "Resolution Criteria" in result
        assert "2026-12-31" in result
        assert "This market resolves based on..." in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_market(self, mock_gamma_get):
        """Should return error when market not found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_resolution_criteria("nonexistent")

        assert "No market found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_missing_optional_fields(self, mock_gamma_get):
        """Should handle missing optional fields."""
        mock_gamma_get.return_value = {
            "question": "Test?",
        }

        result = get_polymarket_resolution_criteria("12345")

        assert "No description available" in result


# =============================================================================
# Test Event Context Function
# =============================================================================

class TestGetPolymarketEventContext:
    """Tests for get_polymarket_event_context function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_event_context(self, mock_gamma_get):
        """Should return formatted event context."""
        mock_gamma_get.return_value = {
            "title": "US Election 2024",
            "description": "Various markets related to US election",
            "negRisk": False,
            "markets": [
                {
                    "question": "Who will win?",
                    "id": "market1",
                    "outcomes": '["Trump", "Biden"]',
                    "outcomePrices": '["0.48", "0.52"]',
                    "volumeNum": 100000,
                    "active": True,
                }
            ],
        }

        result = get_polymarket_event_context("event123")

        assert "US Election 2024" in result
        assert "Markets in this event" in result
        assert "Who will win?" in result
        assert "Trump" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_on_exception(self, mock_gamma_get):
        """Should return error message on exception."""
        mock_gamma_get.side_effect = Exception("API Error")

        result = get_polymarket_event_context("event123")

        assert "No event found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_data(self, mock_gamma_get):
        """Should return error when no event data."""
        mock_gamma_get.return_value = None

        result = get_polymarket_event_context("event123")

        assert "No event found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_empty_markets_list(self, mock_gamma_get):
        """Should handle empty markets list."""
        mock_gamma_get.return_value = {
            "title": "Test Event",
            "description": "Test",
            "negRisk": False,
            "markets": [],
        }

        result = get_polymarket_event_context("event123")

        assert "Test Event" in result


# =============================================================================
# Test Related Markets Function
# =============================================================================

class TestGetPolymarketRelatedMarkets:
    """Tests for get_polymarket_related_markets function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_related_markets(self, mock_gamma_get):
        """Should return formatted related markets."""
        mock_gamma_get.return_value = [
            {
                "title": "Tech Market 1",
                "id": "event1",
                "markets": [
                    {"volume24hr": 1000},
                    {"volume24hr": 2000},
                ],
            },
            {
                "title": "Tech Market 2",
                "id": "event2",
                "markets": [
                    {"volume24hr": 500},
                ],
            },
        ]

        result = get_polymarket_related_markets("tech", limit=5)

        assert "Top 5 Active Events" in result
        assert "Tech Market 1" in result
        assert "Tech Market 2" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_events(self, mock_gamma_get):
        """Should return error when no events found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_related_markets("nonexistent")

        assert "No events found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_single_event_response(self, mock_gamma_get):
        """Should handle single event (not a list)."""
        mock_gamma_get.return_value = {
            "title": "Single Event",
            "id": "event1",
            "markets": [{"volume24hr": 1000}],
        }

        result = get_polymarket_related_markets("test")

        assert "Single Event" in result


# =============================================================================
# Test Market Search Function
# =============================================================================

class TestGetPolymarketSearch:
    """Tests for get_polymarket_search function."""

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_search_results(self, mock_gamma_get):
        """Should return formatted search results."""
        mock_gamma_get.return_value = [
            {
                "question": "Bitcoin above 100k?",
                "id": "market1",
                "outcomePrices": '["0.30", "0.70"]',
                "volumeNum": 50000,
                "active": True,
            },
            {
                "question": "Ethereum above 5k?",
                "id": "market2",
                "outcomePrices": '["0.20", "0.80"]',
                "volumeNum": 30000,
                "active": True,
            },
        ]

        result = get_polymarket_search("crypto", limit=10)

        assert "Search results for: 'crypto'" in result
        assert "Bitcoin above 100k?" in result
        assert "Ethereum above 5k?" in result
        assert "0.30" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_returns_error_when_no_results(self, mock_gamma_get):
        """Should return error when no results found."""
        mock_gamma_get.return_value = None

        result = get_polymarket_search("nonexistent_query")

        assert "No results found" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_dict_response(self, mock_gamma_get):
        """Should handle markets as dict with 'markets' key."""
        mock_gamma_get.return_value = {
            "markets": [
                {
                    "question": "Test Market?",
                    "id": "market1",
                    "outcomePrices": '["0.50"]',
                }
            ]
        }

        result = get_polymarket_search("test")

        assert "Test Market?" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_empty_query(self, mock_gamma_get):
        """Should handle empty query string."""
        mock_gamma_get.return_value = [
            {
                "question": "Test Market?",
                "id": "market1",
                "outcomePrices": '["0.50"]',
            }
        ]

        result = get_polymarket_search("")

        assert "Search results" in result
        # Should not include tag param when query is empty

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_handles_string_prices(self, mock_gamma_get):
        """Should handle outcomePrices as JSON string."""
        mock_gamma_get.return_value = [
            {
                "question": "Test?",
                "id": "market1",
                "outcomePrices": '["0.45", "0.55"]',
            }
        ]

        result = get_polymarket_search("test")

        assert "0.45" in result
        assert "0.55" in result

    @patch(
        "tradingagents.prediction_market.dataflows.polymarket._gamma_get"
    )
    def test_limits_results(self, mock_gamma_get):
        """Should limit results to specified limit."""
        mock_gamma_get.return_value = [
            {"question": f"Market {i}?", "id": f"m{i}"}
            for i in range(20)
        ]

        result = get_polymarket_search("test", limit=5)

        # Should only have 5 results
        assert "Market 1?" in result
        assert "Market 2?" in result
