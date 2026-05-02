"""Unit tests for metrics_writer.py."""
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from metrics_writer import write_metrics


@pytest.fixture
def sample_df():
    """DataFrame with known signal values for deterministic testing."""
    np.random.seed(42)
    n = 100
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({"close": close})
    # rolling_mean with window=5 → first 4 rows are NaN
    df["rolling_mean"] = df["close"].rolling(window=5).mean()
    df["signal"] = (df["close"] > df["rolling_mean"]).astype(float)
    df.loc[df["rolling_mean"].isna(), "signal"] = float("nan")
    return df


@pytest.fixture
def config():
    return {"version": "1.0.0", "seed": 42, "window": 5}


# ---------------------------------------------------------------------------
# Success metrics
# ---------------------------------------------------------------------------


def test_success_metrics_json_structure(tmp_path, sample_df, config):
    """Success JSON must contain all required fields with correct types."""
    output = str(tmp_path / "metrics.json")
    start = time.time()
    write_metrics(output, sample_df, config, start)

    with open(output) as f:
        data = json.load(f)

    assert data["version"] == "1.0.0"
    assert isinstance(data["rows_processed"], int)
    assert data["metric"] == "signal_rate"
    assert isinstance(data["value"], float)
    assert isinstance(data["latency_ms"], int)
    assert data["seed"] == 42
    assert data["status"] == "success"


def test_success_rows_processed(tmp_path, sample_df, config):
    """rows_processed must equal len(df)."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, sample_df, config, time.time())

    with open(output) as f:
        data = json.load(f)

    assert data["rows_processed"] == len(sample_df)


def test_success_signal_rate_value(tmp_path, config):
    """signal_rate must equal mean of non-NaN signal values, rounded to 4 decimals."""
    # Build a DataFrame with a known signal column
    signals = [float("nan")] * 4 + [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    df = pd.DataFrame({"signal": signals})
    expected_rate = round(sum([1, 0, 1, 1, 0, 1]) / 6, 4)

    output = str(tmp_path / "metrics.json")
    write_metrics(output, df, config, time.time())

    with open(output) as f:
        data = json.load(f)

    assert data["value"] == expected_rate


def test_signal_rate_rounded_to_4_decimals(tmp_path, config):
    """signal_rate must be rounded to exactly 4 decimal places."""
    # 1/3 ≈ 0.3333... → rounded to 4 decimals = 0.3333
    signals = [1.0, 0.0, 0.0]
    df = pd.DataFrame({"signal": signals})

    output = str(tmp_path / "metrics.json")
    write_metrics(output, df, config, time.time())

    with open(output) as f:
        data = json.load(f)

    # Verify the value has at most 4 decimal places
    value_str = f"{data['value']:.10f}".rstrip("0")
    decimal_places = len(value_str.split(".")[1]) if "." in value_str else 0
    assert decimal_places <= 4
    assert data["value"] == round(1 / 3, 4)


def test_latency_ms_is_non_negative_integer(tmp_path, sample_df, config):
    """latency_ms must be a non-negative integer."""
    output = str(tmp_path / "metrics.json")
    start = time.time()
    write_metrics(output, sample_df, config, start)

    with open(output) as f:
        data = json.load(f)

    assert isinstance(data["latency_ms"], int)
    assert data["latency_ms"] >= 0


def test_latency_ms_reflects_elapsed_time(tmp_path, sample_df, config):
    """latency_ms must be at least the sleep duration in milliseconds."""
    output = str(tmp_path / "metrics.json")
    start = time.time()
    time.sleep(0.05)  # sleep 50 ms
    write_metrics(output, sample_df, config, start)

    with open(output) as f:
        data = json.load(f)

    assert data["latency_ms"] >= 50


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------


def test_error_metrics_json_structure(tmp_path, config):
    """Error JSON must contain version, status='error', and error_message."""
    output = str(tmp_path / "metrics.json")
    err = ValueError("Missing 'close' column")
    write_metrics(output, None, config, time.time(), error=err)

    with open(output) as f:
        data = json.load(f)

    assert data["status"] == "error"
    assert isinstance(data["version"], str)
    assert "error_message" in data
    assert isinstance(data["error_message"], str)


def test_error_metrics_error_message_content(tmp_path, config):
    """error_message must equal str(error)."""
    output = str(tmp_path / "metrics.json")
    err = RuntimeError("Something went wrong")
    write_metrics(output, None, config, time.time(), error=err)

    with open(output) as f:
        data = json.load(f)

    assert data["error_message"] == "Something went wrong"


def test_error_metrics_version_from_config(tmp_path, config):
    """version in error metrics must come from config when config is provided."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, None, config, time.time(), error=Exception("oops"))

    with open(output) as f:
        data = json.load(f)

    assert data["version"] == "1.0.0"


def test_error_metrics_version_unknown_when_no_config(tmp_path):
    """version must be 'unknown' when config is None."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, None, None, time.time(), error=Exception("oops"))

    with open(output) as f:
        data = json.load(f)

    assert data["version"] == "unknown"


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


def test_json_written_to_correct_path(tmp_path, sample_df, config):
    """JSON file must be created at the specified output_path."""
    output = str(tmp_path / "subdir" / "metrics.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    write_metrics(output, sample_df, config, time.time())

    assert os.path.exists(output)


def test_json_file_is_valid_json(tmp_path, sample_df, config):
    """Written file must be valid JSON."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, sample_df, config, time.time())

    with open(output) as f:
        data = json.load(f)  # raises if invalid JSON

    assert isinstance(data, dict)


# ---------------------------------------------------------------------------
# Stdout
# ---------------------------------------------------------------------------


def test_json_printed_to_stdout(tmp_path, sample_df, config, capsys):
    """Metrics JSON must be printed to stdout."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, sample_df, config, time.time())

    captured = capsys.readouterr()
    printed = json.loads(captured.out.strip())
    assert printed["status"] == "success"


def test_error_json_printed_to_stdout(tmp_path, config, capsys):
    """Error metrics JSON must be printed to stdout."""
    output = str(tmp_path / "metrics.json")
    write_metrics(output, None, config, time.time(), error=Exception("fail"))

    captured = capsys.readouterr()
    printed = json.loads(captured.out.strip())
    assert printed["status"] == "error"
