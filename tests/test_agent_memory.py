"""Tests for tradingagents.agents.utils.memory module."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open

import pytest

from tradingagents.agents.utils.memory import TradingMemoryLog


class TestTradingMemoryLogInit:
    """Tests for TradingMemoryLog initialization."""

    def test_default_init(self):
        """Without config, log_path should be None."""
        log = TradingMemoryLog()
        assert log._log_path is None
        assert log._max_entries is None

    def test_init_with_path(self, tmp_path):
        """With memory_log_path, should set path and create parent dirs."""
        config = {"memory_log_path": str(tmp_path / "subdir" / "log.md")}
        log = TradingMemoryLog(config)
        assert log._log_path == tmp_path / "subdir" / "log.md"
        assert (tmp_path / "subdir").exists()

    def test_init_with_max_entries(self, tmp_path):
        """With memory_log_max_entries, should set rotation cap."""
        config = {
            "memory_log_path": str(tmp_path / "log.md"),
            "memory_log_max_entries": 10,
        }
        log = TradingMemoryLog(config)
        assert log._max_entries == 10

    def test_init_with_zero_max_entries(self, tmp_path):
        """Zero max_entries should disable rotation."""
        config = {
            "memory_log_path": str(tmp_path / "log.md"),
            "memory_log_max_entries": 0,
        }
        log = TradingMemoryLog(config)
        assert log._max_entries == 0


class TestStoreDecision:
    """Tests for store_decision method."""

    def test_no_op_when_no_log_path(self):
        """Should return without error when log_path is None."""
        log = TradingMemoryLog()
        log.store_decision("AAPL", "2024-01-01", "Buy signal")

    @patch("tradingagents.agents.utils.memory.parse_rating", return_value="Buy")
    def test_store_decision_basic(self, mock_parse, tmp_path):
        """Basic decision storage creates entry."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")

        content = (tmp_path / "log.md").read_text()
        assert "[2024-01-01 | AAPL | Buy | pending]" in content
        assert "DECISION:" in content
        assert "Buy signal" in content

    @patch("tradingagents.agents.utils.memory.parse_rating", return_value="Sell")
    def test_store_decision_with_rating(self, mock_parse, tmp_path):
        """Rating should be extracted and stored."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("TSLA", "2024-02-15", "Sell - overvalued")

        content = (tmp_path / "log.md").read_text()
        assert "[2024-02-15 | TSLA | Sell | pending]" in content

    @patch("tradingagents.agents.utils.memory.parse_rating", return_value="Hold")
    def test_idempotent_no_duplicate_pending(self, mock_parse, tmp_path):
        """Same (date, ticker, pending) should not create duplicate."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "First decision")
        log.store_decision("AAPL", "2024-01-01", "Second decision")

        content = (tmp_path / "log.md").read_text()
        count = content.count("[2024-01-01 | AAPL |")
        assert count == 1

    def test_store_decision_different_ticker_allowed(self, tmp_path):
        """Different tickers should create separate entries."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "AAPL decision")
        log.store_decision("GOOGL", "2024-01-01", "GOOGL decision")

        content = (tmp_path / "log.md").read_text()
        assert "AAPL decision" in content
        assert "GOOGL decision" in content


class TestLoadEntries:
    """Tests for load_entries method."""

    def test_empty_when_no_log_path(self):
        """Should return empty list when log_path is None."""
        log = TradingMemoryLog()
        assert log.load_entries() == []

    def test_empty_when_file_missing(self, tmp_path):
        """Should return empty list when file doesn't exist."""
        config = {"memory_log_path": str(tmp_path / "nonexistent.md")}
        log = TradingMemoryLog(config)
        assert log.load_entries() == []

    def test_parse_pending_entry(self, tmp_path):
        """Pending entries should be parsed correctly."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")

        entries = log.load_entries()
        assert len(entries) == 1
        assert entries[0]["date"] == "2024-01-01"
        assert entries[0]["ticker"] == "AAPL"
        assert entries[0]["pending"] is True
        assert "Buy signal" in entries[0]["decision"]

    def test_parse_resolved_entry(self, tmp_path):
        """Resolved entries with returns should be parsed."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.update_with_outcome(
            "AAPL", "2024-01-01",
            raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good trade"
        )

        entries = log.load_entries()
        assert len(entries) == 1
        assert entries[0]["pending"] is False
        assert entries[0]["reflection"] == "Good trade"

    def test_skip_invalid_tag_line(self, tmp_path):
        """Lines without proper tag format should be skipped."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        # Manually write malformed entry
        with open(tmp_path / "log.md", "w") as f:
            f.write("Not a valid tag\n\nDECISION:\nSome decision")

        entries = log.load_entries()
        assert entries == []


class TestGetPendingEntries:
    """Tests for get_pending_entries method."""

    def test_empty_when_no_entries(self, tmp_path):
        """Should return empty list when no entries exist."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)
        assert log.get_pending_entries() == []

    def test_returns_only_pending(self, tmp_path):
        """Should return only entries marked as pending."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy 1")
        log.store_decision("GOOGL", "2024-01-02", "Hold 2")
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Done"
        )

        pending = log.get_pending_entries()
        assert len(pending) == 1
        assert pending[0]["ticker"] == "GOOGL"


class TestGetPastContext:
    """Tests for get_past_context method."""

    def test_empty_when_no_log_path(self):
        """Should return empty string when log_path is None."""
        log = TradingMemoryLog()
        assert log.get_past_context("AAPL") == ""

    def test_empty_when_no_entries(self, tmp_path):
        """Should return empty string when no entries."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)
        assert log.get_past_context("AAPL") == ""

    def test_returns_same_ticker_context(self, tmp_path):
        """Should return context for same ticker entries."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal 1")
        log.store_decision("AAPL", "2024-01-02", "Buy signal 2")
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Trade 1"
        )
        log.update_with_outcome(
            "AAPL", "2024-01-02", raw_return=-0.02, alpha_return=-0.01,
            holding_days=5, reflection="Trade 2"
        )

        context = log.get_past_context("AAPL")
        assert "Past analyses of AAPL" in context
        assert "Buy signal 2" in context  # Most recent first

    def test_returns_cross_ticker_context(self, tmp_path):
        """Should return cross-ticker lessons."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "AAPL decision")
        log.store_decision("GOOGL", "2024-01-02", "GOOGL decision")
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="AAPL lesson"
        )
        log.update_with_outcome(
            "GOOGL", "2024-01-02", raw_return=0.03, alpha_return=0.01,
            holding_days=8, reflection="GOOGL lesson"
        )

        context = log.get_past_context("AAPL")
        assert "Recent cross-ticker lessons:" in context
        assert "GOOGL lesson" in context

    def test_respects_n_same_limit(self, tmp_path):
        """Should limit same-ticker entries to n_same."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        for i in range(5):
            log.store_decision("AAPL", f"2024-01-{i+1:02d}", f"Decision {i}")
            log.update_with_outcome(
                "AAPL", f"2024-01-{i+1:02d}", raw_return=0.01, alpha_return=0.005,
                holding_days=5, reflection=f"Reflection {i}"
            )

        context = log.get_past_context("AAPL", n_same=2, n_cross=0)
        assert context.count("Decision") == 2  # Only 2 same-ticker entries

    def test_respects_n_cross_limit(self, tmp_path):
        """Should limit cross-ticker entries to n_cross."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "AAPL decision")
        for ticker in ["GOOGL", "MSFT", "AMZN", "TSLA"]:
            log.store_decision(ticker, "2024-01-01", f"{ticker} decision")
            log.update_with_outcome(
                ticker, "2024-01-01", raw_return=0.01, alpha_return=0.005,
                holding_days=5, reflection=f"{ticker} lesson"
            )

        context = log.get_past_context("AAPL", n_same=5, n_cross=2)
        # Count actual ticker + lesson occurrences (excluding header "cross-ticker lessons:")
        assert "TSLA lesson" in context
        assert "AMZN lesson" in context
        assert "GOOGL lesson" not in context  # Should be excluded by n_cross=2
        assert "MSFT lesson" not in context


class TestUpdateWithOutcome:
    """Tests for update_with_outcome method."""

    def test_no_op_when_no_log_path(self):
        """Should return without error when log_path is None."""
        log = TradingMemoryLog()
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good trade"
        )

    def test_no_op_when_file_missing(self, tmp_path):
        """Should return without error when file doesn't exist."""
        config = {"memory_log_path": str(tmp_path / "nonexistent.md")}
        log = TradingMemoryLog(config)
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good trade"
        )

    def test_updates_pending_to_resolved(self, tmp_path):
        """Should replace pending tag with resolved tag including returns."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.update_with_outcome(
            "AAPL", "2024-01-01",
            raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good trade"
        )

        content = (tmp_path / "log.md").read_text()
        assert "| pending]" not in content
        assert "+5.0%" in content
        assert "+2.0%" in content
        assert "10d]" in content
        assert "REFLECTION:" in content
        assert "Good trade" in content

    def test_returns_early_when_not_found(self, tmp_path):
        """Should return without error when pending entry not found."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.update_with_outcome(
            "GOOGL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good trade"
        )

        content = (tmp_path / "log.md").read_text()
        assert "| pending]" in content  # Original still pending


class TestBatchUpdateWithOutcomes:
    """Tests for batch_update_with_outcomes method."""

    def test_no_op_when_no_updates(self, tmp_path):
        """Should return without error with empty updates."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)
        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.batch_update_with_outcomes([])

        content = (tmp_path / "log.md").read_text()
        assert "| pending]" in content

    def test_updates_multiple_entries(self, tmp_path):
        """Should update multiple entries in one call."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy AAPL")
        log.store_decision("GOOGL", "2024-01-02", "Buy GOOGL")

        updates = [
            {
                "ticker": "AAPL", "trade_date": "2024-01-01",
                "raw_return": 0.05, "alpha_return": 0.02,
                "holding_days": 10, "reflection": "AAPL done"
            },
            {
                "ticker": "GOOGL", "trade_date": "2024-01-02",
                "raw_return": 0.03, "alpha_return": 0.01,
                "holding_days": 5, "reflection": "GOOGL done"
            },
        ]
        log.batch_update_with_outcomes(updates)

        content = (tmp_path / "log.md").read_text()
        assert "| pending]" not in content
        assert "AAPL done" in content
        assert "GOOGL done" in content


class TestApplyRotation:
    """Tests for _apply_rotation internal method."""

    def test_no_rotation_when_disabled(self, tmp_path):
        """Should not rotate when max_entries is None."""
        config = {
            "memory_log_path": str(tmp_path / "log.md"),
            "memory_log_max_entries": None,
        }
        log = TradingMemoryLog(config)

        for i in range(15):
            log.store_decision("AAPL", f"2024-01-{i+1:02d}", f"Decision {i}")
            log.update_with_outcome(
                "AAPL", f"2024-01-{i+1:02d}", raw_return=0.01, alpha_return=0.005,
                holding_days=5, reflection=f"Reflection {i}"
            )

        entries = log.load_entries()
        assert len(entries) == 15

    def test_rotation_keeps_pending(self, tmp_path):
        """Should always keep pending entries during rotation."""
        config = {
            "memory_log_path": str(tmp_path / "log.md"),
            "memory_log_max_entries": 3,
        }
        log = TradingMemoryLog(config)

        # Create 5 resolved entries
        for i in range(5):
            log.store_decision("AAPL", f"2024-01-{(i%28)+1:02d}", f"Decision {i}")
            log.update_with_outcome(
                "AAPL", f"2024-01-{(i%28)+1:02d}", raw_return=0.01, alpha_return=0.005,
                holding_days=5, reflection=f"Reflection {i}"
            )
        # Create 2 pending entries
        log.store_decision("AAPL", "2024-01-10", "Pending 1")
        log.store_decision("AAPL", "2024-01-11", "Pending 2")

        entries = log.load_entries()
        pending = [e for e in entries if e.get("pending")]
        resolved = [e for e in entries if not e.get("pending")]

        assert len(pending) == 2  # All pending kept
        assert len(resolved) == 3  # Only 3 resolved kept

    def test_rotation_removes_oldest_resolved(self, tmp_path):
        """Should remove oldest resolved entries when over cap."""
        config = {
            "memory_log_path": str(tmp_path / "log.md"),
            "memory_log_max_entries": 2,
        }
        log = TradingMemoryLog(config)

        for i in range(4):
            log.store_decision("AAPL", f"2024-01-{i+1:02d}", f"Decision {i}")
            log.update_with_outcome(
                "AAPL", f"2024-01-{i+1:02d}", raw_return=0.01, alpha_return=0.005,
                holding_days=5, reflection=f"Reflection {i}"
            )

        entries = log.load_entries()
        assert len(entries) == 2
        # Oldest entries (2024-01-01, 2024-01-02) should be dropped
        dates = [e["date"] for e in entries]
        assert "2024-01-03" in dates
        assert "2024-01-04" in dates


class TestParseEntry:
    """Tests for _parse_entry internal method."""

    def test_handles_empty_lines(self, tmp_path):
        """Should handle entries with empty body lines."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Decision with spaces")

        entries = log.load_entries()
        assert len(entries) == 1
        assert entries[0]["decision"] == "Decision with spaces"

    def test_extracts_reflection(self, tmp_path):
        """Should extract reflection from entry body."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Learned something"
        )

        entries = log.load_entries()
        assert entries[0]["reflection"] == "Learned something"


class TestFormatHelpers:
    """Tests for _format_full and _format_reflection_only helpers."""

    def test_format_full_with_all_fields(self, tmp_path):
        """_format_full should include all fields."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        log.store_decision("AAPL", "2024-01-01", "Buy signal")
        log.update_with_outcome(
            "AAPL", "2024-01-01", raw_return=0.05, alpha_return=0.02,
            holding_days=10, reflection="Good"
        )

        entries = log.load_entries()
        formatted = log._format_full(entries[0])

        assert "[2024-01-01 | AAPL" in formatted
        assert "+5.0%" in formatted
        assert "DECISION:" in formatted
        assert "REFLECTION:" in formatted

    def test_format_reflection_only_truncates_long_decision(self, tmp_path):
        """_format_reflection_only should truncate decisions over 300 chars when no reflection."""
        config = {"memory_log_path": str(tmp_path / "log.md")}
        log = TradingMemoryLog(config)

        long_decision = "A" * 400
        log.store_decision("AAPL", "2024-01-01", long_decision)
        # Don't update with outcome - no reflection means truncation should apply

        entries = log.load_entries()
        formatted = log._format_reflection_only(entries[0])

        assert len(formatted) < len(long_decision) + 50
        assert formatted.endswith("...")
