#!/usr/bin/env python3
"""Generate a synthetic evaluation dataset from documents or contexts.

This is the main entry point for the synthetic dataset generation workflow.
It reads source documents, generates evaluation goldens using DeepEval's
Synthesizer, and exports the results to a local file or Confident AI.

Usage:
    python scripts/generate_dataset.py --config config/default.yaml
    python scripts/generate_dataset.py --config config/default.yaml --docs data/sample_docs/sample.txt
    python scripts/generate_dataset.py --config config/default.yaml --output-format jsonl
    python scripts/generate_dataset.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config_loader import load_config
from src.generation.synthesizer_factory import create_synthesizer
from src.generation.golden_generator import (
    generate_goldens_from_contexts,
    generate_goldens_from_docs,
)
from src.export.dataset_export import push_dataset, save_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--docs",
        type=str,
        nargs="+",
        help="Override document paths from config (space-separated file paths)",
    )
    parser.add_argument(
        "--max-goldens-per-context",
        type=int,
        help="Override max goldens per context from config",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["json", "csv", "jsonl"],
        help="Override output format from config",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Override output directory from config",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Output file name (auto-generated with timestamp if not set)",
    )
    parser.add_argument(
        "--push-alias",
        type=str,
        help="Push dataset to Confident AI with this alias (requires CONFIDENT_API_KEY)",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Override the LLM model for synthesis (e.g., gpt-4o-mini)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load configuration
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.docs:
        cfg.setdefault("source", {})["document_paths"] = args.docs
    if args.max_goldens_per_context:
        cfg.setdefault("generation", {})["max_goldens_per_context"] = args.max_goldens_per_context
    if args.output_format:
        cfg.setdefault("export", {})["format"] = args.output_format
    if args.output_dir:
        cfg.setdefault("export", {})["directory"] = args.output_dir
    if args.model:
        cfg.setdefault("synthesizer", {})["model"] = args.model

    # Step 1: Resolve source material
    source_cfg = cfg.get("source", {})
    document_paths = source_cfg.get("document_paths", [])
    contexts = source_cfg.get("contexts")

    if not document_paths and not contexts:
        logger.error(
            "No source material provided. Specify document_paths in config or use --docs."
        )
        sys.exit(1)

    # Validate document paths exist
    if document_paths:
        for doc_path in document_paths:
            if not Path(doc_path).exists():
                logger.error("Document not found: %s", doc_path)
                sys.exit(1)

    # Step 2: Create the synthesizer
    logger.info("Step 2: Configuring the Synthesizer")
    synthesizer = create_synthesizer(cfg)

    # Step 3: Generate goldens
    logger.info("Step 3: Generating goldens")
    if contexts:
        goldens = generate_goldens_from_contexts(synthesizer, contexts, cfg)
    else:
        goldens = generate_goldens_from_docs(synthesizer, document_paths, cfg)

    if not goldens:
        logger.warning("No goldens were generated. Check your source material and configuration.")
        sys.exit(0)

    logger.info("Generated %d goldens total", len(goldens))

    # Log a preview of the first golden
    first = goldens[0]
    logger.info("Sample golden - Input: %s", first.input[:100] if first.input else "N/A")
    if first.expected_output:
        logger.info(
            "Sample golden - Expected output: %s",
            first.expected_output[:100],
        )

    # Step 5: Export dataset
    logger.info("Step 5: Exporting dataset")
    file_path = save_dataset(goldens, cfg, file_name=args.output_file)
    logger.info("Dataset saved to: %s", file_path)

    # Optional: push to Confident AI
    if args.push_alias:
        cfg.setdefault("export", {})["push_to_cloud"] = True
        push_dataset(goldens, alias=args.push_alias, cfg=cfg)

    # Report synthesis cost if available
    if hasattr(synthesizer, "synthesis_cost") and synthesizer.synthesis_cost is not None:
        logger.info("Total synthesis cost: $%.4f", synthesizer.synthesis_cost)

    logger.info("Synthetic dataset generation completed successfully!")


if __name__ == "__main__":
    main()
