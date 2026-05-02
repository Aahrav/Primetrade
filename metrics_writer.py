"""Metrics writer for the MLOps Batch Pipeline."""
import json
import time
from typing import Optional

import pandas as pd


def write_metrics(
    output_path: str,
    df: pd.DataFrame,
    config: dict,
    start_time: float,
    error: Optional[Exception] = None,
) -> None:
    """Compute and write pipeline metrics to a JSON file and stdout.

    Args:
        output_path: Path for JSON output file.
        df: Processed DataFrame (or None if error occurred).
        config: Configuration dictionary containing seed, window, version.
        start_time: Pipeline start timestamp from time.time().
        error: Optional exception if pipeline failed.
    """
    if error is None:
        rows_processed = len(df)
        signal_rate = round(float(df["signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": config.get("version", "unknown"),
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": config.get("seed"),
            "status": "success",
        }
    else:
        version = config.get("version", "unknown") if config else "unknown"
        metrics = {
            "version": version,
            "status": "error",
            "error_message": str(error),
        }

    with open(output_path, "w") as f:
        json.dump(metrics, f)

    print(json.dumps(metrics))
