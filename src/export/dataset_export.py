"""Dataset export to local files and Confident AI cloud.

Supports saving in JSON, CSV, and JSONL formats, as well as pushing
to the Confident AI platform for team review and management.
"""

import logging
from typing import Any, Dict, List, Optional

from deepeval.dataset import EvaluationDataset, Golden

logger = logging.getLogger(__name__)


def _create_dataset(goldens: List[Golden]) -> EvaluationDataset:
    """Wrap a list of goldens in an EvaluationDataset."""
    dataset = EvaluationDataset(goldens=goldens)
    logger.info("Created EvaluationDataset with %d goldens", len(goldens))
    return dataset


def save_dataset(
    goldens: List[Golden],
    cfg: Dict[str, Any],
    file_name: Optional[str] = None,
) -> str:
    """Save generated goldens to a local file.

    Args:
        goldens: List of Golden objects to save.
        cfg: Full configuration dictionary.
        file_name: Optional file name override (auto-generated if None).

    Returns:
        Path to the saved file.
    """
    export_cfg = cfg.get("export", {})
    file_type = export_cfg.get("format", "json")
    directory = export_cfg.get("directory", "output")
    name = file_name or export_cfg.get("file_name")

    dataset = _create_dataset(goldens)

    logger.info("Saving dataset as %s to %s/", file_type, directory)
    file_path = dataset.save_as(
        file_type=file_type,
        directory=directory,
        file_name=name,
    )

    logger.info("Dataset saved to %s", file_path)
    return file_path


def push_dataset(
    goldens: List[Golden],
    alias: str,
    cfg: Dict[str, Any],
) -> None:
    """Push generated goldens to Confident AI.

    Requires CONFIDENT_API_KEY to be set (via `deepeval login` or environment variable).

    Args:
        goldens: List of Golden objects to push.
        alias: Dataset name on Confident AI.
        cfg: Full configuration dictionary.
    """
    export_cfg = cfg.get("export", {})
    if not export_cfg.get("push_to_cloud", False):
        logger.info("Cloud push is disabled, skipping")
        return

    cloud_alias = alias or export_cfg.get("dataset_alias", "synthetic-dataset")

    dataset = _create_dataset(goldens)

    logger.info("Pushing dataset to Confident AI as '%s'", cloud_alias)
    dataset.push(alias=cloud_alias)
    logger.info("Dataset pushed successfully")
