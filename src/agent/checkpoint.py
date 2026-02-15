"""
Checkpoint loading for DreamerV3 evaluation.

Loads pretrained agent parameters from a checkpoint file. Only the agent
state is restored (parameters, counters) — replay buffer and step counter
from the checkpoint are ignored since evaluation doesn't need them.

Source reference: embodied/run/eval_only.py:L59-61
"""

import logging
from typing import Any

import elements

logger = logging.getLogger(__name__)


def load_checkpoint(agent: Any, checkpoint_path: str) -> None:
    """Load agent parameters from a pretrained checkpoint.

    Creates an elements.Checkpoint, binds the agent to it, and loads
    only the 'agent' key from the checkpoint file. This restores the
    world model, policy, and value network parameters to their trained state.

    Args:
        agent: DreamerV3 agent instance to load parameters into.
        checkpoint_path: Path to the checkpoint file.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
        AssertionError: If checkpoint_path is empty.
    """
    assert checkpoint_path, (
        "Checkpoint path is required for evaluation. "
        "Provide --from_checkpoint <path>."
    )
    logger.info("Loading checkpoint from: %s", checkpoint_path)
    cp = elements.Checkpoint()
    cp.agent = agent
    cp.load(checkpoint_path, keys=["agent"])
    logger.info("Checkpoint loaded successfully")
