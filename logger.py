"""Logger setup for the MLOps Batch Pipeline."""
import logging
import sys


def setup_logger(log_file: str) -> logging.Logger:
    """Configure and return a logger with file and stdout handlers.

    Args:
        log_file: Path to the log file.

    Returns:
        Configured logging.Logger instance named "mlops_pipeline".
    """
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Stream handler (stdout)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger
