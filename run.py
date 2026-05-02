"""CLI entry point for the MLOps Batch Pipeline."""

import argparse
import sys
import time
import traceback

from config_loader import load_config
from data_loader import load_data
from logger import setup_logger
from metrics_writer import write_metrics
from signal_generator import generate_signals


def main():
    # 1. Parse arguments
    parser = argparse.ArgumentParser(description="MLOps Batch Pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output JSON metrics file")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    # 2. Setup logger
    logger = setup_logger(args.log_file)

    # 3. Log job start with timestamp
    logger.info("Job started")

    # 4. Record start_time
    start_time = time.time()

    config = {}

    # 5. Try block: full pipeline execution
    try:
        # a. Load config
        config = load_config(args.config)

        # b. Log config values
        logger.info(
            "Config loaded: seed=%s, window=%s, version=%s",
            config.get("seed"),
            config.get("window"),
            config.get("version"),
        )

        # c. Load data
        df = load_data(args.input)

        # d. Log rows loaded
        logger.info("Data loaded: %d rows", len(df))

        # e. Generate signals
        df = generate_signals(df, config["window"])

        # f. Log signal generation complete
        logger.info("Signal generation complete")

        # g. Write success metrics
        write_metrics(args.output, df, config, start_time)

        # h. Log job end (success)
        logger.info("Job completed successfully")

        # i. Exit with code 0
        sys.exit(0)

    # 6. Except block: error handling
    except Exception as e:
        # a. Log error with full traceback
        logger.error("Pipeline failed: %s\n%s", e, traceback.format_exc())

        # b. Write error metrics
        write_metrics(args.output, None, config, start_time, error=e)

        # c. Log job end (error)
        logger.info("Job completed with errors")

        # d. Exit with code 1
        sys.exit(1)


if __name__ == "__main__":
    main()
