"""YAML configuration loading and validation.

Loads a YAML configuration file and validates that required sections
are present with sensible values.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

_REQUIRED_SECTIONS = ["synthesizer"]


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required configuration sections are missing.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info("Loading configuration from %s", config_path)

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    for section in _REQUIRED_SECTIONS:
        if section not in cfg:
            raise ValueError(
                f"Missing required configuration section: '{section}'"
            )

    # Validate source section has at least one input type
    source_cfg = cfg.get("source", {})
    has_docs = bool(source_cfg.get("document_paths"))
    has_contexts = bool(source_cfg.get("contexts"))
    if not has_docs and not has_contexts:
        logger.warning(
            "No 'document_paths' or 'contexts' specified in source config. "
            "You must provide source material via config or CLI arguments."
        )

    return cfg
