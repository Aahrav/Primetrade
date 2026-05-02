"""Property-based test for pipeline determinism.

# Feature: mlops-batch-pipeline, Property 9: Pipeline Determinism

For any identical combination of input CSV data, configuration (seed, window,
version), the pipeline SHALL produce byte-for-byte identical metrics.json
output when executed multiple times.

Validates: Requirements 7.1, 7.2
"""

import hashlib
import os
import tempfile
from unittest.mock import patch

import pandas as pd
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from config_loader import load_config
from data_loader import load_data
from metrics_writer import write_metrics
from signal_generator import generate_signals

# Fixed wall-clock time used for both runs so latency_ms is identical
_FIXED_TIME = 1_000_000.0


def _run_pipeline(input_csv: str, config_yaml: str, output_json: str) -> None:
    """Run the pipeline components in sequence (without sys.exit).

    time.time() is patched to a fixed constant so that latency_ms is
    identical across repeated runs with identical inputs.
    """
    with patch("metrics_writer.time.time", return_value=_FIXED_TIME):
        config = load_config(config_yaml)
        df = load_data(input_csv)
        df = generate_signals(df, config["window"])
        # start_time == _FIXED_TIME → latency_ms = int((_FIXED_TIME - _FIXED_TIME) * 1000) = 0
        write_metrics(output_json, df, config, start_time=_FIXED_TIME)


def _sha256(path: str) -> str:
    """Return the SHA256 hex digest of the file at *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Generate a list of close prices: at least 2 values so window=1 is valid
close_prices_strategy = st.lists(
    st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    min_size=2,
    max_size=200,
)

config_strategy = st.fixed_dictionaries(
    {
        "seed": st.integers(min_value=0, max_value=2**31 - 1),
        "window": st.integers(min_value=1, max_value=50),
        "version": st.text(
            alphabet=st.characters(
                whitelist_categories=("Lu", "Ll", "Nd"),
                whitelist_characters="._-",
            ),
            min_size=1,
            max_size=20,
        ),
    }
)


# ---------------------------------------------------------------------------
# Property 9: Pipeline Determinism
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(close_prices=close_prices_strategy, config=config_strategy)
def test_pipeline_determinism(close_prices, config):
    """Property 9: Pipeline Determinism

    For any identical combination of input CSV data and configuration
    (seed, window, version), the pipeline SHALL produce byte-for-byte
    identical metrics.json output when executed multiple times.

    Validates: Requirements 7.1, 7.2
    """
    # Clamp window to the number of rows so the pipeline always succeeds
    config = dict(config)
    config["window"] = max(1, min(config["window"], len(close_prices)))

    df_input = pd.DataFrame({"close": close_prices})

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write shared input CSV (identical for both runs)
        input_csv = os.path.join(tmpdir, "data.csv")
        df_input.to_csv(input_csv, index=False)

        # Write shared config YAML (identical for both runs)
        config_yaml = os.path.join(tmpdir, "config.yaml")
        with open(config_yaml, "w") as f:
            yaml.dump(config, f)

        # --- First run ---
        output1 = os.path.join(tmpdir, "metrics_run1.json")
        _run_pipeline(input_csv, config_yaml, output1)

        # --- Second run ---
        output2 = os.path.join(tmpdir, "metrics_run2.json")
        _run_pipeline(input_csv, config_yaml, output2)

        # --- Verify byte-for-byte identity via SHA256 ---
        hash1 = _sha256(output1)
        hash2 = _sha256(output2)

        assert hash1 == hash2, (
            f"Pipeline produced different metrics.json outputs for identical inputs.\n"
            f"Run 1 hash: {hash1}\n"
            f"Run 2 hash: {hash2}\n"
            f"Run 1 content: {open(output1).read()}\n"
            f"Run 2 content: {open(output2).read()}"
        )
