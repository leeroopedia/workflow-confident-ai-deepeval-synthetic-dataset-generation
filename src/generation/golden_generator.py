"""Golden generation from documents and pre-chunked contexts.

Wraps DeepEval's Synthesizer methods with logging and configuration-driven
parameter resolution.
"""

import logging
from typing import Any, Dict, List, Optional

from deepeval.dataset import Golden
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig

logger = logging.getLogger(__name__)


def _build_context_construction_config(
    cfg: Dict[str, Any],
) -> Optional[ContextConstructionConfig]:
    """Build a ContextConstructionConfig from the config dictionary."""
    cc_cfg = cfg.get("context_construction")
    if not cc_cfg:
        return None

    return ContextConstructionConfig(
        chunk_size=cc_cfg.get("chunk_size", 1024),
        chunk_overlap=cc_cfg.get("chunk_overlap", 0),
        max_contexts_per_document=cc_cfg.get("max_contexts_per_document", 3),
        min_contexts_per_document=cc_cfg.get("min_contexts_per_document", 1),
        max_context_length=cc_cfg.get("max_context_length", 3),
        min_context_length=cc_cfg.get("min_context_length", 1),
        context_quality_threshold=cc_cfg.get("context_quality_threshold", 0.5),
        context_similarity_threshold=cc_cfg.get("context_similarity_threshold", 0.0),
        max_retries=cc_cfg.get("max_retries", 3),
    )


def generate_goldens_from_docs(
    synthesizer: Synthesizer,
    document_paths: List[str],
    cfg: Dict[str, Any],
) -> List[Golden]:
    """Generate goldens from document files.

    Documents are chunked, embedded, and used to create contextually relevant
    question-answer pairs.

    Args:
        synthesizer: Configured Synthesizer instance.
        document_paths: Paths to source documents (.txt, .pdf, .docx, .md).
        cfg: Full configuration dictionary.

    Returns:
        List of generated Golden objects.
    """
    gen_cfg = cfg.get("generation", {})
    include_expected_output = gen_cfg.get("include_expected_output", True)
    max_goldens_per_context = gen_cfg.get("max_goldens_per_context", 2)

    context_config = _build_context_construction_config(cfg)

    logger.info(
        "Generating goldens from %d document(s) with max_goldens_per_context=%d",
        len(document_paths),
        max_goldens_per_context,
    )

    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=document_paths,
        include_expected_output=include_expected_output,
        max_goldens_per_context=max_goldens_per_context,
        context_construction_config=context_config,
    )

    logger.info("Generated %d goldens from documents", len(goldens))
    return goldens


def generate_goldens_from_contexts(
    synthesizer: Synthesizer,
    contexts: List[List[str]],
    cfg: Dict[str, Any],
    source_files: Optional[List[str]] = None,
) -> List[Golden]:
    """Generate goldens from pre-chunked text contexts.

    Skips the document chunking step and uses provided context groups directly.

    Args:
        synthesizer: Configured Synthesizer instance.
        contexts: List of context groups, where each group is a list of text chunks.
        cfg: Full configuration dictionary.
        source_files: Optional list of source file names (one per context group).

    Returns:
        List of generated Golden objects.
    """
    gen_cfg = cfg.get("generation", {})
    include_expected_output = gen_cfg.get("include_expected_output", True)
    max_goldens_per_context = gen_cfg.get("max_goldens_per_context", 2)

    logger.info(
        "Generating goldens from %d context group(s) with max_goldens_per_context=%d",
        len(contexts),
        max_goldens_per_context,
    )

    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=include_expected_output,
        max_goldens_per_context=max_goldens_per_context,
        source_files=source_files,
    )

    logger.info("Generated %d goldens from contexts", len(goldens))
    return goldens
