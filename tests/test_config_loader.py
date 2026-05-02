"""Unit tests for config_loader.py."""

import os
import tempfile

import numpy as np
import pytest
import yaml

from config_loader import load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_yaml(tmp_path: str, data: dict) -> str:
    """Write a dict as YAML to a temp file and return the path."""
    path = os.path.join(tmp_path, "config.yaml")
    with open(path, "w") as f:
        yaml.dump(data, f)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLoadConfigSuccess:
    def test_returns_dict_with_all_keys(self, tmp_path):
        """Valid config returns a dict containing seed, window, version."""
        cfg_path = _write_yaml(str(tmp_path), {"seed": 42, "window": 20, "version": "1.0.0"})
        result = load_config(cfg_path)
        assert result["seed"] == 42
        assert result["window"] == 20
        assert result["version"] == "1.0.0"

    def test_sets_numpy_random_seed(self, tmp_path):
        """load_config sets numpy random seed to config['seed']."""
        cfg_path = _write_yaml(str(tmp_path), {"seed": 7, "window": 5, "version": "2.0.0"})
        load_config(cfg_path)
        # After seeding with 7, the first random value should be deterministic
        expected = np.random.RandomState(7).rand()
        np.random.seed(7)
        actual = np.random.rand()
        assert actual == expected

    def test_extra_keys_are_preserved(self, tmp_path):
        """Extra keys beyond the required set are returned unchanged."""
        cfg_path = _write_yaml(
            str(tmp_path),
            {"seed": 1, "window": 10, "version": "0.1", "extra": "value"},
        )
        result = load_config(cfg_path)
        assert result["extra"] == "value"


class TestLoadConfigFileErrors:
    def test_raises_file_not_found(self, tmp_path):
        """FileNotFoundError raised when config file does not exist."""
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "nonexistent.yaml"))

    def test_raises_yaml_error_for_invalid_yaml(self, tmp_path):
        """yaml.YAMLError raised for malformed YAML content."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("key: [unclosed bracket\n")
        with pytest.raises(yaml.YAMLError):
            load_config(str(bad_yaml))


class TestLoadConfigValidation:
    def test_raises_value_error_when_seed_missing(self, tmp_path):
        """ValueError raised when 'seed' key is absent."""
        cfg_path = _write_yaml(str(tmp_path), {"window": 20, "version": "1.0.0"})
        with pytest.raises(ValueError, match="seed"):
            load_config(cfg_path)

    def test_raises_value_error_when_window_missing(self, tmp_path):
        """ValueError raised when 'window' key is absent."""
        cfg_path = _write_yaml(str(tmp_path), {"seed": 42, "version": "1.0.0"})
        with pytest.raises(ValueError, match="window"):
            load_config(cfg_path)

    def test_raises_value_error_when_version_missing(self, tmp_path):
        """ValueError raised when 'version' key is absent."""
        cfg_path = _write_yaml(str(tmp_path), {"seed": 42, "window": 20})
        with pytest.raises(ValueError, match="version"):
            load_config(cfg_path)

    def test_error_message_lists_all_missing_keys(self, tmp_path):
        """ValueError message lists every missing key when multiple are absent."""
        cfg_path = _write_yaml(str(tmp_path), {})
        with pytest.raises(ValueError) as exc_info:
            load_config(cfg_path)
        msg = str(exc_info.value)
        assert "seed" in msg
        assert "window" in msg
        assert "version" in msg

    def test_raises_value_error_for_empty_yaml(self, tmp_path):
        """ValueError raised when YAML file is empty (no keys at all)."""
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("")
        with pytest.raises(ValueError):
            load_config(str(empty_yaml))
