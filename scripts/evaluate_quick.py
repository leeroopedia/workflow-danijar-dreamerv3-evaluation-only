#!/usr/bin/env python3
"""
Quick evaluation using DreamerV3's built-in eval_only runner directly.

This script bypasses the modular src/ structure and calls the original
DreamerV3 main() function with --script eval_only. Use this when you
want the simplest possible path to evaluation without any customization.

Usage:
    python scripts/evaluate_quick.py --configs atari --task atari_pong \\
        --from_checkpoint /path/to/checkpoint --script eval_only

    python scripts/evaluate_quick.py --configs dmc_vision \\
        --task dmc_walker_walk --from_checkpoint /path/to/checkpoint \\
        --script eval_only --run.envs 2
"""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run DreamerV3 evaluation using the built-in eval_only script mode."""
    import dreamerv3

    logger.info("Starting DreamerV3 evaluation via built-in runner")
    dreamerv3.main(["--script", "eval_only"])


if __name__ == "__main__":
    main()
