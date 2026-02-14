#!/usr/bin/env python3
"""Simulate multi-turn conversations from a generated golden dataset.

Reads goldens from a previously exported JSON file (or generates new ones),
then uses DeepEval's ConversationSimulator to create multi-turn conversation
test cases by simulating user interactions with a chatbot callback.

Usage:
    python scripts/simulate_conversations.py --config config/default.yaml --goldens-file output/goldens.json
    python scripts/simulate_conversations.py --config config/default.yaml --goldens-file output/goldens.json --num-turns 8
    python scripts/simulate_conversations.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepeval.dataset import Golden

from src.utils.config_loader import load_config
from src.simulation.conversation import simulate_conversations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _placeholder_chatbot(message: str) -> str:
    """Placeholder chatbot callback for demonstration.

    Replace this with your actual chatbot function, e.g., an OpenAI API call
    or a local model inference function.
    """
    return f"Thank you for your message: '{message}'. This is a placeholder response."


def _load_goldens_from_file(file_path: str) -> list[Golden]:
    """Load goldens from a JSON file exported by generate_dataset.py."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Goldens file not found: {file_path}")

    with open(path) as f:
        data = json.load(f)

    goldens = []
    items = data if isinstance(data, list) else data.get("goldens", data.get("test_cases", []))
    for item in items:
        goldens.append(
            Golden(
                input=item.get("input", ""),
                expected_output=item.get("expected_output") or item.get("expectedOutput"),
                context=item.get("context"),
            )
        )
    logger.info("Loaded %d goldens from %s", len(goldens), file_path)
    return goldens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--goldens-file",
        type=str,
        required=True,
        help="Path to a JSON file containing goldens to simulate from",
    )
    parser.add_argument(
        "--num-turns",
        type=int,
        help="Override number of conversation turns from config",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to save simulated conversations (default: output)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)

    # Enable conversation simulation
    cfg.setdefault("conversation", {})["enabled"] = True
    if args.num_turns:
        cfg["conversation"]["num_turns"] = args.num_turns

    # Load goldens from file
    goldens = _load_goldens_from_file(args.goldens_file)

    if not goldens:
        logger.error("No goldens found in %s", args.goldens_file)
        sys.exit(1)

    # Run simulation
    logger.info("Starting conversation simulation with %d goldens", len(goldens))
    conversations = simulate_conversations(
        goldens=goldens,
        chatbot_callback=_placeholder_chatbot,
        cfg=cfg,
    )

    if not conversations:
        logger.warning("No conversations were generated")
        sys.exit(0)

    logger.info("Generated %d simulated conversations", len(conversations))

    # Save conversations to JSON
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"conversations_{timestamp}.json"

    conversation_data = []
    for conv in conversations:
        turns = []
        if hasattr(conv, "turns"):
            for turn in conv.turns:
                turns.append({
                    "role": getattr(turn, "role", "unknown"),
                    "content": getattr(turn, "content", ""),
                })
        conversation_data.append({"turns": turns})

    with open(output_path, "w") as f:
        json.dump(conversation_data, f, indent=2)

    logger.info("Conversations saved to %s", output_path)
    logger.info("Conversation simulation completed successfully!")


if __name__ == "__main__":
    main()
