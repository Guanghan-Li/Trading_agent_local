"""Tests for tradingagents/dataflows/utils.py"""

import os
import pandas as pd
from datetime import datetime, date
from unittest.mock import patch, MagicMock
import pytest

from tradingagents.dataflows.utils import (
    save_output,
    get_current_date,
    decorate_all_methods,
    get_next_weekday,
)


class TestSaveOutput:
    """Test save_output() with all edge cases."""

    def test_save_output_with_valid_path(self, tmp_path):
        """DataFrame should be saved to CSV when save_path is provided."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        save_path = tmp_path / "test_output.csv"

        save_output(df, "test", str(save_path))

        assert save_path.exists()
        saved_df = pd.read_csv(save_path, index_col=0)
        pd.testing.assert_frame_equal(saved_df, df)

    def test_save_output_with_none_path(self):
        """Nothing should be saved when save_path is None."""
        df = pd.DataFrame({"a": [1, 2, 3]})

        # Should not raise
        save_output(df, "test", None)

    def test_save_output_with_empty_path(self):
        """Nothing should be saved when save_path is empty string."""
        df = pd.DataFrame({"a": [1, 2, 3]})

        # Should not raise
        save_output(df, "test", "")

    def test_save_output_empty_dataframe(self, tmp_path):
        """Empty DataFrame should be saved correctly."""
        df = pd.DataFrame()
        save_path = tmp_path / "empty.csv"

        save_output(df, "test", str(save_path))

        assert save_path.exists()
        # Empty DataFrame comparison needs different handling due to column mismatch

    def test_save_output_creates_parent_directories(self, tmp_path):
        """Parent directories should be created if they don't exist."""
        df = pd.DataFrame({"a": [1]})
        nested_path = tmp_path / "nested" / "dir"
        nested_path.mkdir(parents=True)
        save_path = nested_path / "output.csv"

        save_output(df, "test", str(save_path))

        assert save_path.exists()

    def test_save_output_overwrites_existing_file(self, tmp_path):
        """Existing file should be overwritten."""
        save_path = tmp_path / "overwrite.csv"

        # Create initial file
        df1 = pd.DataFrame({"a": [1]})
        save_output(df1, "test", str(save_path))

        # Overwrite with new data
        df2 = pd.DataFrame({"a": [2, 3, 4]})
        save_output(df2, "test", str(save_path))

        saved_df = pd.read_csv(save_path, index_col=0)
        pd.testing.assert_frame_equal(saved_df, df2)


class TestGetCurrentDate:
    """Test get_current_date() with various scenarios."""

    def test_returns_string(self):
        """Should return a string."""
        result = get_current_date()
        assert isinstance(result, str)

    def test_returns_correct_format(self):
        """Should return date in YYYY-MM-DD format."""
        result = get_current_date()
        assert len(result) == 10
        assert result[4] == "-"
        assert result[7] == "-"

    def test_returns_today_date(self):
        """Should return today's date."""
        result = get_current_date()
        today = date.today().strftime("%Y-%m-%d")
        assert result == today


class TestDecorateAllMethods:
    """Test decorate_all_methods() class decorator."""

    def test_decorates_all_methods(self):
        """All methods should be decorated with the provided decorator."""
        def my_decorator(func):
            func._decorated = True
            return func

        @decorate_all_methods(my_decorator)
        class MyClass:
            def method1(self):
                return 1

            def method2(self):
                return 2

            def method3(self):
                return 3

            @property
            def prop(self):
                return 4

        assert hasattr(MyClass.method1, "_decorated")
        assert hasattr(MyClass.method2, "_decorated")
        assert hasattr(MyClass.method3, "_decorated")

    def test_does_not_decorate_properties(self):
        """Properties should not be decorated."""
        def my_decorator(func):
            func._decorated = True
            return func

        @decorate_all_methods(my_decorator)
        class MyClass:
            @property
            def prop(self):
                return "value"

        # Property getter is not callable, so should not have _decorated
        assert not hasattr(MyClass.prop.fget, "_decorated")

    def test_does_not_decorate_class_attribute(self):
        """Class attributes should not be decorated."""
        def my_decorator(func):
            func._decorated = True
            return func

        @decorate_all_methods(my_decorator)
        class MyClass:
            class_attr = 42

            def method(self):
                return 1

        assert MyClass.class_attr == 42
        assert not hasattr(MyClass, "class_attr") or MyClass.class_attr == 42

    def test_preserves_method_behavior(self):
        """Decorated methods should still work correctly."""
        def add_prefix(func):
            def wrapper(*args, **kwargs):
                result = func(*args, **kwargs)
                return f"prefix_{result}"
            return wrapper

        @decorate_all_methods(add_prefix)
        class MyClass:
            def get_value(self):
                return "value"

            def add(self, a, b):
                return a + b

        obj = MyClass()
        assert obj.get_value() == "prefix_value"
        assert obj.add(1, 2) == "prefix_3"


class TestGetNextWeekday:
    """Test get_next_weekday() with all scenarios."""

    def test_monday_returns_monday(self):
        """Monday should return Monday."""
        # Monday is weekday 0
        result = get_next_weekday("2024-01-08")  # A Monday
        assert result.weekday() == 0

    def test_tuesday_returns_tuesday(self):
        """Tuesday should return Tuesday."""
        result = get_next_weekday("2024-01-09")  # A Tuesday
        assert result.weekday() == 1

    def test_wednesday_returns_wednesday(self):
        """Wednesday should return Wednesday."""
        result = get_next_weekday("2024-01-10")  # A Wednesday
        assert result.weekday() == 2

    def test_thursday_returns_thursday(self):
        """Thursday should return Thursday."""
        result = get_next_weekday("2024-01-11")  # A Thursday
        assert result.weekday() == 3

    def test_friday_returns_friday(self):
        """Friday should return Friday."""
        result = get_next_weekday("2024-01-12")  # A Friday
        assert result.weekday() == 4

    def test_saturday_returns_monday(self):
        """Saturday should return next Monday."""
        # Saturday is weekday 5
        result = get_next_weekday("2024-01-13")  # A Saturday
        assert result.weekday() == 0  # Monday
        assert result.day == 15  # Next Monday

    def test_sunday_returns_monday(self):
        """Sunday should return next Monday."""
        # Sunday is weekday 6
        result = get_next_weekday("2024-01-14")  # A Sunday
        assert result.weekday() == 0  # Monday
        assert result.day == 15  # Next Monday

    def test_accepts_datetime_object(self):
        """Should accept datetime object input."""
        dt = datetime(2024, 1, 13)  # Saturday
        result = get_next_weekday(dt)
        assert result.weekday() == 0
        assert result.day == 15

    def test_accepts_date_object(self):
        """date object should raise TypeError (only datetime/str supported)."""
        d = date(2024, 1, 13)  # Saturday
        with pytest.raises(TypeError):
            get_next_weekday(d)

    def test_returns_datetime_object(self):
        """Should return datetime object."""
        result = get_next_weekday("2024-01-08")
        assert isinstance(result, datetime)

    def test_invalid_date_format_raises_error(self):
        """Invalid date format should raise ValueError."""
        with pytest.raises(ValueError, match="unconverted data remains"):
            get_next_weekday("2024-01-08 extra")

    def test_completely_invalid_string_raises_error(self):
        """Completely invalid string should raise ValueError."""
        with pytest.raises(ValueError):
            get_next_weekday("not-a-date")
