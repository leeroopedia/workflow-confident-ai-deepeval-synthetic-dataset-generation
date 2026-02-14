"""Factory for creating and configuring DeepEval Synthesizer instances.

Creates a Synthesizer with the appropriate model, concurrency, and quality
settings based on a configuration dictionary.
"""

import logging
from typing import Any, Dict, Optional

from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import (
    EvolutionConfig,
    FiltrationConfig,
    StylingConfig,
)

logger = logging.getLogger(__name__)

# Maps config keys to Evolution enum values
_EVOLUTION_KEY_MAP = {
    "reasoning": "REASONING",
    "multicontext": "MULTICONTEXT",
    "concretizing": "CONCRETIZING",
    "constrained": "CONSTRAINED",
    "comparative": "COMPARATIVE",
    "hypothetical": "HYPOTHETICAL",
    "in_breadth": "IN_BREADTH",
}


def _build_filtration_config(cfg: Dict[str, Any]) -> Optional[FiltrationConfig]:
    """Build a FiltrationConfig from the 'filtration' section of the config."""
    filtration_cfg = cfg.get("filtration")
    if not filtration_cfg:
        return None
    return FiltrationConfig(
        synthetic_input_quality_threshold=filtration_cfg.get(
            "synthetic_input_quality_threshold", 0.5
        ),
        max_quality_retries=filtration_cfg.get("max_quality_retries", 3),
    )


def _build_evolution_config(cfg: Dict[str, Any]) -> Optional[EvolutionConfig]:
    """Build an EvolutionConfig from the 'evolution' section of the config."""
    from deepeval.synthesizer.types import Evolution

    evolution_cfg = cfg.get("evolution")
    if not evolution_cfg:
        return None

    evolutions_raw = evolution_cfg.get("evolutions", {})
    evolutions = {}
    for key, weight in evolutions_raw.items():
        enum_name = _EVOLUTION_KEY_MAP.get(key)
        if enum_name and hasattr(Evolution, enum_name):
            evolutions[Evolution[enum_name]] = weight
        else:
            logger.warning("Unknown evolution type '%s', skipping", key)

    return EvolutionConfig(
        num_evolutions=evolution_cfg.get("num_evolutions", 1),
        evolutions=evolutions if evolutions else None,
    )


def _build_styling_config(cfg: Dict[str, Any]) -> Optional[StylingConfig]:
    """Build a StylingConfig from the 'styling' section of the config."""
    styling_cfg = cfg.get("styling")
    if not styling_cfg:
        return None

    has_values = any(
        styling_cfg.get(k)
        for k in ("scenario", "task", "input_format", "expected_output_format")
    )
    if not has_values:
        return None

    return StylingConfig(
        scenario=styling_cfg.get("scenario"),
        task=styling_cfg.get("task"),
        input_format=styling_cfg.get("input_format"),
        expected_output_format=styling_cfg.get("expected_output_format"),
    )


def create_synthesizer(cfg: Dict[str, Any]) -> Synthesizer:
    """Create a configured Synthesizer instance.

    Args:
        cfg: Full configuration dictionary (parsed from YAML).

    Returns:
        A configured Synthesizer ready to generate goldens.
    """
    synth_cfg = cfg.get("synthesizer", {})

    model = synth_cfg.get("model", "gpt-4o")
    async_mode = synth_cfg.get("async_mode", True)
    max_concurrent = synth_cfg.get("max_concurrent", 50)
    cost_tracking = synth_cfg.get("cost_tracking", True)

    filtration_config = _build_filtration_config(cfg)
    evolution_config = _build_evolution_config(cfg)
    styling_config = _build_styling_config(cfg)

    logger.info(
        "Creating Synthesizer with model=%s, async_mode=%s, max_concurrent=%d",
        model,
        async_mode,
        max_concurrent,
    )

    synthesizer = Synthesizer(
        model=model,
        async_mode=async_mode,
        max_concurrent=max_concurrent,
        filtration_config=filtration_config,
        evolution_config=evolution_config,
        styling_config=styling_config,
        cost_tracking=cost_tracking,
    )

    return synthesizer
