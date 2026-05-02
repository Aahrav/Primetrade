"""Property-based test for metrics file persistence.

# Feature: mlops-batch-pipeline, Property 11: Metrics File Persistence

For both successful and failing pipeline runs, metrics.json must be written
to the requested output path before the process exits.

Validates: Requirements 10.7
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st


def _write_config(path, seed: int, window: int, version: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"seed": seed, "window": window, "version": version}, f)


def _run_pipeline(input_path: str, config_path: str, output_path: str, log_path: str):
    return subprocess.run(
        [
            sys.executable,
            "run.py",
            "--input",
            input_path,
            "--config",
            config_path,
            "--output",
            output_path,
            "--log-file",
            log_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@settings(max_examples=100, deadline=None)
@given(
    rows=st.integers(min_value=2, max_value=100),
    window=st.integers(min_value=1, max_value=50),
    scenario=st.sampled_from(
        [
            "success",
            "missing_input",
            "missing_config",
            "missing_close_column",
            "empty_csv",
        ]
    ),
)
def test_metrics_file_persistence(rows, window, scenario):
    """Property 11: Metrics file exists at output path on success and error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        output_path = root / "metrics.json"
        log_path = root / "pipeline.log"
        input_path = root / "input.csv"
        config_path = root / "config.yaml"

        # Common valid assets; scenarios selectively invalidate one.
        valid_df = pd.DataFrame({"close": [100.0 + i for i in range(rows)]})
        valid_df.to_csv(input_path, index=False)
        _write_config(
            config_path,
            seed=42,
            window=max(1, min(window, rows)),
            version="1.0.0",
        )

        if scenario == "missing_input":
            input_path = root / "does_not_exist.csv"
        elif scenario == "missing_config":
            config_path = root / "does_not_exist.yaml"
        elif scenario == "missing_close_column":
            pd.DataFrame({"open": [1.0, 2.0], "high": [2.0, 3.0]}).to_csv(input_path, index=False)
        elif scenario == "empty_csv":
            pd.DataFrame(columns=["close"]).to_csv(input_path, index=False)

        result = _run_pipeline(str(input_path), str(config_path), str(output_path), str(log_path))

        assert output_path.exists(), (
            "metrics.json was not written before process exit. "
            f"scenario={scenario}, returncode={result.returncode}, stderr={result.stderr}"
        )

        with open(output_path, encoding="utf-8") as f:
            metrics = json.load(f)

        if scenario == "success":
            assert result.returncode == 0
            assert metrics["status"] == "success"
        else:
            assert result.returncode == 1
            assert metrics["status"] == "error"
            assert isinstance(metrics.get("error_message"), str)
