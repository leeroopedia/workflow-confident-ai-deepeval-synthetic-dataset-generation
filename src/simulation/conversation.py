"""Multi-turn conversation simulation using DeepEval's ConversationSimulator.

Extends single-turn goldens into realistic multi-turn conversations by
simulating user interactions with a chatbot callback function.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

from deepeval.dataset import Golden
from deepeval.simulator import ConversationSimulator

logger = logging.getLogger(__name__)


def simulate_conversations(
    goldens: List[Golden],
    chatbot_callback: Callable[[str], str],
    cfg: Dict[str, Any],
    simulator_model: Optional[str] = None,
) -> List:
    """Simulate multi-turn conversations from generated goldens.

    Uses DeepEval's ConversationSimulator to extend single-turn goldens
    into multi-turn conversation scenarios.

    Args:
        goldens: List of Golden objects to use as conversation seeds.
        chatbot_callback: Function that takes a user message and returns a bot response.
        cfg: Full configuration dictionary.
        simulator_model: Optional model for the simulated user role.

    Returns:
        List of ConversationalTestCase objects with multi-turn conversations.
    """
    conv_cfg = cfg.get("conversation", {})

    if not conv_cfg.get("enabled", False):
        logger.info("Conversation simulation is disabled, skipping")
        return []

    max_concurrent = conv_cfg.get("max_concurrent", 5)
    language = conv_cfg.get("language", "English")
    async_mode = conv_cfg.get("async_mode", True)
    model = simulator_model or conv_cfg.get("simulator_model")

    logger.info(
        "Starting conversation simulation with %d goldens, max_concurrent=%d, language=%s",
        len(goldens),
        max_concurrent,
        language,
    )

    simulator = ConversationSimulator(
        model_callback=chatbot_callback,
        simulator_model=model,
        max_concurrent=max_concurrent,
        async_mode=async_mode,
        language=language,
    )

    num_turns = conv_cfg.get("num_turns", 5)

    # Convert goldens to conversational goldens for simulation
    from deepeval.dataset import ConversationalGolden

    conversational_goldens = []
    for golden in goldens:
        conv_golden = ConversationalGolden(
            input=golden.input,
            expected_output=golden.expected_output,
            context=golden.context,
        )
        conversational_goldens.append(conv_golden)

    simulator.simulate(
        conversational_goldens=conversational_goldens,
        num_turns=num_turns,
    )

    conversations = simulator.simulated_conversations
    logger.info("Simulated %d conversations", len(conversations))
    return conversations
