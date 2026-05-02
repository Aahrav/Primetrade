"""Unit tests for signal_generator.py.

Requirements: 3.1, 3.2, 3.3, 4.1, 4.2
"""

import math

import numpy as np
import pandas as pd
import pytest

from signal_generator import generate_signals


def make_df(close_values):
    """Helper to build a minimal DataFrame with a 'close' column."""
    return pd.DataFrame({'close': close_values})


# ---------------------------------------------------------------------------
# Rolling mean computation
# ---------------------------------------------------------------------------

class TestRollingMean:
    def test_rolling_mean_known_values(self):
        """Rolling mean matches manually computed values for a known window."""
        close = [1.0, 2.0, 3.0, 4.0, 5.0]
        df = make_df(close)
        result = generate_signals(df, window=3)

        # First two rows should be NaN
        assert math.isnan(result['rolling_mean'].iloc[0])
        assert math.isnan(result['rolling_mean'].iloc[1])

        # Row 2: mean(1, 2, 3) = 2.0
        assert result['rolling_mean'].iloc[2] == pytest.approx(2.0)
        # Row 3: mean(2, 3, 4) = 3.0
        assert result['rolling_mean'].iloc[3] == pytest.approx(3.0)
        # Row 4: mean(3, 4, 5) = 4.0
        assert result['rolling_mean'].iloc[4] == pytest.approx(4.0)

    def test_rolling_mean_output_length_matches_input(self):
        """Output DataFrame has the same number of rows as the input."""
        df = make_df(range(10))
        result = generate_signals(df, window=3)
        assert len(result) == len(df)

    def test_rolling_mean_nan_in_first_window_minus_one_rows(self):
        """First (window-1) rows of rolling_mean are NaN."""
        window = 5
        df = make_df(range(10))
        result = generate_signals(df, window=window)

        for i in range(window - 1):
            assert math.isnan(result['rolling_mean'].iloc[i]), (
                f"Expected NaN at row {i}, got {result['rolling_mean'].iloc[i]}"
            )

    def test_rolling_mean_no_nan_after_window_rows(self):
        """Rows from index (window-1) onward have non-NaN rolling_mean."""
        window = 4
        df = make_df(range(10))
        result = generate_signals(df, window=window)

        for i in range(window - 1, len(result)):
            assert not math.isnan(result['rolling_mean'].iloc[i]), (
                f"Unexpected NaN at row {i}"
            )


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

class TestSignalGeneration:
    def test_signal_is_1_when_close_above_rolling_mean(self):
        """Signal is 1 when close > rolling_mean."""
        # close values are strictly increasing; after window rows the close
        # will always be above the rolling mean of previous values.
        close = [1.0, 2.0, 3.0, 4.0, 5.0]
        df = make_df(close)
        result = generate_signals(df, window=3)

        # Row 2: close=3, mean(1,2,3)=2 → 3 > 2 → signal=1
        assert result['signal'].iloc[2] == 1
        # Row 3: close=4, mean(2,3,4)=3 → 4 > 3 → signal=1
        assert result['signal'].iloc[3] == 1

    def test_signal_is_0_when_close_below_rolling_mean(self):
        """Signal is 0 when close <= rolling_mean."""
        # Strictly decreasing sequence: close is always below the rolling mean
        close = [5.0, 4.0, 3.0, 2.0, 1.0]
        df = make_df(close)
        result = generate_signals(df, window=3)

        # Row 2: close=3, mean(5,4,3)=4 → 3 < 4 → signal=0
        assert result['signal'].iloc[2] == 0
        # Row 3: close=2, mean(4,3,2)=3 → 2 < 3 → signal=0
        assert result['signal'].iloc[3] == 0

    def test_signal_values_are_binary_for_non_nan_rows(self):
        """All non-NaN signal values are either 0 or 1."""
        np.random.seed(0)
        close = np.random.randn(50) + 100
        df = make_df(close)
        result = generate_signals(df, window=5)

        non_nan_signals = result['signal'].dropna()
        assert set(non_nan_signals.unique()).issubset({0, 1})

    def test_signal_is_nan_where_rolling_mean_is_nan(self):
        """Signal is NaN for the first (window-1) rows."""
        window = 4
        df = make_df(range(10))
        result = generate_signals(df, window=window)

        for i in range(window - 1):
            assert math.isnan(result['signal'].iloc[i]), (
                f"Expected NaN signal at row {i}, got {result['signal'].iloc[i]}"
            )


# ---------------------------------------------------------------------------
# NaN handling
# ---------------------------------------------------------------------------

class TestNaNHandling:
    def test_nan_count_equals_window_minus_one(self):
        """Exactly (window-1) NaN values appear in rolling_mean."""
        window = 6
        df = make_df(range(20))
        result = generate_signals(df, window=window)

        nan_count = result['rolling_mean'].isna().sum()
        assert nan_count == window - 1

    def test_signal_nan_count_equals_rolling_mean_nan_count(self):
        """NaN count in signal matches NaN count in rolling_mean."""
        window = 5
        df = make_df(range(15))
        result = generate_signals(df, window=window)

        assert result['signal'].isna().sum() == result['rolling_mean'].isna().sum()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_window_equals_dataframe_length(self):
        """Window size equal to DataFrame length: only last row is non-NaN."""
        n = 5
        df = make_df(range(1, n + 1))
        result = generate_signals(df, window=n)

        # First (n-1) rows should be NaN
        for i in range(n - 1):
            assert math.isnan(result['rolling_mean'].iloc[i])
            assert math.isnan(result['signal'].iloc[i])

        # Last row should have a valid rolling_mean and signal
        assert not math.isnan(result['rolling_mean'].iloc[-1])
        assert result['signal'].iloc[-1] in (0, 1)

    def test_window_size_of_1(self):
        """Window size of 1: rolling_mean equals close, signal is always 0."""
        close = [1.0, 2.0, 3.0]
        df = make_df(close)
        result = generate_signals(df, window=1)

        # No NaN rows with window=1
        assert result['rolling_mean'].isna().sum() == 0
        assert result['signal'].isna().sum() == 0

        # rolling_mean should equal close for window=1
        pd.testing.assert_series_equal(
            result['rolling_mean'].reset_index(drop=True),
            result['close'].reset_index(drop=True),
            check_names=False,
        )

        # close == rolling_mean → close > rolling_mean is False → signal = 0
        assert (result['signal'] == 0).all()

    def test_original_dataframe_not_mutated(self):
        """generate_signals does not mutate the input DataFrame."""
        df = make_df([1.0, 2.0, 3.0, 4.0, 5.0])
        original_columns = list(df.columns)
        generate_signals(df, window=3)
        assert list(df.columns) == original_columns

    def test_returns_dataframe(self):
        """generate_signals returns a pandas DataFrame."""
        df = make_df([1.0, 2.0, 3.0])
        result = generate_signals(df, window=2)
        assert isinstance(result, pd.DataFrame)

    def test_output_contains_required_columns(self):
        """Output DataFrame contains 'rolling_mean' and 'signal' columns."""
        df = make_df([1.0, 2.0, 3.0])
        result = generate_signals(df, window=2)
        assert 'rolling_mean' in result.columns
        assert 'signal' in result.columns
