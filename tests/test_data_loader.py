"""Unit tests for data_loader.py.

Covers requirements: 2.2, 2.3, 2.4, 2.5, 2.6
"""

import os
import textwrap

import pandas as pd
import pytest

from data_loader import load_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_csv(tmp_path, filename: str, content: str) -> str:
    """Write *content* to a file inside *tmp_path* and return its path."""
    path = os.path.join(str(tmp_path), filename)
    with open(path, "w") as f:
        f.write(content)
    return path


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------

class TestLoadDataSuccess:
    def test_returns_dataframe_with_close_column(self, tmp_path):
        """Valid CSV with a 'close' column returns a non-empty DataFrame."""
        csv_path = _write_csv(
            tmp_path,
            "data.csv",
            "open,high,low,close,volume\n"
            "100.0,101.0,99.0,100.5,500000\n"
            "101.0,102.0,100.0,101.5,600000\n",
        )
        df = load_data(csv_path)
        assert isinstance(df, pd.DataFrame)
        assert "close" in df.columns
        assert len(df) == 2

    def test_returns_all_columns_present_in_csv(self, tmp_path):
        """All columns in the CSV are present in the returned DataFrame."""
        csv_path = _write_csv(
            tmp_path,
            "data.csv",
            "open,high,low,close,volume\n"
            "1.0,2.0,0.5,1.5,100000\n",
        )
        df = load_data(csv_path)
        assert set(df.columns) == {"open", "high", "low", "close", "volume"}

    def test_close_column_values_are_correct(self, tmp_path):
        """The 'close' column values match what was written to the CSV."""
        csv_path = _write_csv(
            tmp_path,
            "data.csv",
            "close\n10.0\n20.0\n30.0\n",
        )
        df = load_data(csv_path)
        assert list(df["close"]) == [10.0, 20.0, 30.0]

    def test_csv_with_only_close_column(self, tmp_path):
        """A CSV containing only the 'close' column is accepted."""
        csv_path = _write_csv(tmp_path, "data.csv", "close\n42.0\n")
        df = load_data(csv_path)
        assert len(df) == 1
        assert df["close"].iloc[0] == 42.0


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

class TestLoadDataFileNotFound:
    def test_raises_file_not_found_for_missing_file(self, tmp_path):
        """FileNotFoundError is raised when the file does not exist.

        Validates: Requirements 2.3
        """
        missing_path = os.path.join(str(tmp_path), "nonexistent.csv")
        with pytest.raises(FileNotFoundError):
            load_data(missing_path)

    def test_error_message_contains_path(self, tmp_path):
        """The FileNotFoundError message includes the missing path."""
        missing_path = os.path.join(str(tmp_path), "missing.csv")
        with pytest.raises(FileNotFoundError, match="missing.csv"):
            load_data(missing_path)


class TestLoadDataEmptyFile:
    def test_raises_value_error_for_header_only_csv(self, tmp_path):
        """ValueError('Empty data file') raised when CSV has a header but no rows.

        Validates: Requirements 2.5
        """
        csv_path = _write_csv(tmp_path, "empty.csv", "open,high,low,close,volume\n")
        with pytest.raises(ValueError, match="Empty data file"):
            load_data(csv_path)

    def test_raises_value_error_for_completely_empty_file(self, tmp_path):
        """ValueError raised when the file is completely empty (no header).

        pandas reads a completely empty file as an empty DataFrame.
        Validates: Requirements 2.5
        """
        csv_path = _write_csv(tmp_path, "empty.csv", "")
        with pytest.raises((ValueError, pd.errors.EmptyDataError)):
            load_data(csv_path)


class TestLoadDataMissingCloseColumn:
    def test_raises_value_error_when_close_column_absent(self, tmp_path):
        """ValueError("Missing 'close' column") raised when 'close' is not present.

        Validates: Requirements 2.6
        """
        csv_path = _write_csv(
            tmp_path,
            "no_close.csv",
            "open,high,low,volume\n100.0,101.0,99.0,500000\n",
        )
        with pytest.raises(ValueError, match="Missing 'close' column"):
            load_data(csv_path)

    def test_raises_value_error_with_unrelated_columns(self, tmp_path):
        """ValueError raised when CSV has columns but none named 'close'.

        Validates: Requirements 2.6
        """
        csv_path = _write_csv(
            tmp_path,
            "wrong_cols.csv",
            "price,amount\n1.0,100\n2.0,200\n",
        )
        with pytest.raises(ValueError, match="Missing 'close' column"):
            load_data(csv_path)


class TestLoadDataInvalidCSV:
    def test_raises_parser_error_for_malformed_csv(self, tmp_path):
        """pd.errors.ParserError raised for a corrupt/malformed CSV file.

        Validates: Requirements 2.4
        """
        # A file with inconsistent column counts triggers a ParserError
        malformed_content = textwrap.dedent("""\
            open,high,low,close,volume
            100.0,101.0,99.0,100.5,500000,extra_field,another
            bad,,,,
            "unclosed quote,100.0
        """)
        csv_path = _write_csv(tmp_path, "malformed.csv", malformed_content)
        with pytest.raises(pd.errors.ParserError):
            load_data(csv_path)
