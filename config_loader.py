"""Configuration loader for the MLOps Batch Pipeline."""

import numpy as np
import yaml


REQUIRED_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    """Load and validate pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration values (seed, window, version).

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML syntax.
        ValueError: If any required keys (seed, window, version) are missing.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    missing_keys = REQUIRED_KEYS - set(config.keys())
    if missing_keys:
        missing_list = ", ".join(sorted(missing_keys))
        raise ValueError(
            f"Configuration is missing required keys: {missing_list}"
        )

    np.random.seed(config["seed"])

    return config
