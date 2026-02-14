"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config_loader import load_config


def _write_yaml(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        yaml.dump(data, f)


def test_load_valid_config(tmp_path):
    config_data = {
        "synthesizer": {"model": "gpt-4o", "async_mode": True},
        "source": {"document_paths": ["data/sample.txt"]},
    }
    config_file = tmp_path / "config.yaml"
    _write_yaml(config_file, config_data)

    cfg = load_config(str(config_file))
    assert cfg["synthesizer"]["model"] == "gpt-4o"
    assert cfg["source"]["document_paths"] == ["data/sample.txt"]


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")


def test_load_config_missing_required_section(tmp_path):
    config_data = {"source": {"document_paths": ["data/sample.txt"]}}
    config_file = tmp_path / "config.yaml"
    _write_yaml(config_file, config_data)

    with pytest.raises(ValueError, match="Missing required configuration section"):
        load_config(str(config_file))


def test_load_config_empty_file(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    with pytest.raises(ValueError, match="empty"):
        load_config(str(config_file))
