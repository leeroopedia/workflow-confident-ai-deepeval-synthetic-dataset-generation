#!/usr/bin/env python3
"""Preview goldens from an exported dataset file.

Reads a JSON, CSV, or JSONL file and displays the goldens in a formatted
table for quick inspection.

Usage:
    python scripts/preview_goldens.py output/20250101_120000.json
    python scripts/preview_goldens.py output/dataset.jsonl --limit 5
    python scripts/preview_goldens.py --help
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _truncate(text: str, max_len: int = 80) -> str:
    """Truncate text to max_len characters."""
    if not text:
        return ""
    return text[:max_len] + "..." if len(text) > max_len else text


def _load_json(path: Path) -> list:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("goldens", data.get("test_cases", []))


def _load_jsonl(path: Path) -> list:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _load_csv(path: Path) -> list:
    items = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append(dict(row))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("file", type=str, help="Path to the dataset file")
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of goldens to display (default: 20)",
    )
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        logger.error("File not found: %s", args.file)
        sys.exit(1)

    ext = path.suffix.lower()
    if ext == ".json":
        items = _load_json(path)
    elif ext == ".jsonl":
        items = _load_jsonl(path)
    elif ext == ".csv":
        items = _load_csv(path)
    else:
        logger.error("Unsupported file format: %s (use .json, .jsonl, or .csv)", ext)
        sys.exit(1)

    total = len(items)
    display_count = min(total, args.limit)
    logger.info("Loaded %d goldens from %s (showing first %d)", total, path, display_count)

    print(f"\n{'='*100}")
    print(f"Dataset: {path.name} ({total} goldens)")
    print(f"{'='*100}\n")

    for i, item in enumerate(items[:display_count]):
        input_text = item.get("input", "N/A")
        expected = item.get("expected_output") or item.get("expectedOutput", "N/A")
        context = item.get("context", [])
        source = item.get("source_file") or item.get("sourceFile", "N/A")

        print(f"--- Golden #{i + 1} ---")
        print(f"  Input:           {_truncate(input_text)}")
        print(f"  Expected Output: {_truncate(str(expected))}")
        if context:
            ctx_preview = context[0] if isinstance(context, list) else str(context)
            print(f"  Context:         {_truncate(str(ctx_preview))}")
        print(f"  Source:          {source}")
        print()

    if total > display_count:
        print(f"... and {total - display_count} more goldens (use --limit to see more)")


if __name__ == "__main__":
    main()
