#!/usr/bin/env python3
"""
Evaluate a pretrained DreamerV3 agent on an environment.

Loads a pretrained checkpoint and runs the agent policy in eval mode
to collect episode scores, lengths, and other metrics. No training
or gradient updates are performed.

Usage:
    # Evaluate on Atari Pong
    python scripts/evaluate.py --configs atari --task atari_pong \\
        --from_checkpoint /path/to/checkpoint

    # Evaluate on DMC Walker Walk
    python scripts/evaluate.py --configs dmc_vision --task dmc_walker_walk \\
        --from_checkpoint /path/to/checkpoint

    # Evaluate with fewer envs for debugging
    python scripts/evaluate.py --configs atari --task atari_pong \\
        --from_checkpoint /path/to/checkpoint --envs 1 --debug True

    # Evaluate with custom step limit and logging
    python scripts/evaluate.py --configs crafter --task crafter_reward \\
        --from_checkpoint /path/to/checkpoint --steps 100000 \\
        --logger.outputs [jsonl,tensorboard]
"""

import logging
import pathlib
import sys
from functools import partial as bind

# Ensure project root is importable
project_root = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import elements
import portal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main(argv=None):
    """Main entry point for DreamerV3 evaluation.

    Orchestrates the full evaluation pipeline:
      1. Load and merge configuration
      2. Initialize portal for parallel environments
      3. Build agent and environments
      4. Load pretrained checkpoint
      5. Run evaluation loop
      6. Log results
    """
    from src.config.loader import load_config, build_run_args
    from src.agent.builder import make_agent
    from src.agent.checkpoint import load_checkpoint
    from src.environment.factory import make_env
    from src.logging.logger_factory import make_logger
    from src.evaluation.runner import run_evaluation

    # Step 1: Configuration loading
    logger.info("Loading configuration...")
    config = load_config(argv)
    args = build_run_args(config)

    assert args.from_checkpoint, (
        "Checkpoint path is required for evaluation-only mode. "
        "Provide --from_checkpoint <path>."
    )

    logdir = elements.Path(config.logdir)
    logger.info("Logdir: %s", logdir)
    if not config.script.endswith(("_env", "_replay")):
        logdir.mkdir()
        config.save(logdir / "config.yaml")

    # Initialize portal for parallel env support
    def init():
        elements.timer.global_timer.enabled = config.logger.timer

    portal.setup(
        errfile=config.errfile and logdir / "error",
        clientkw=dict(logging_color="cyan"),
        serverkw=dict(logging_color="cyan"),
        initfns=[init],
        ipv6=config.ipv6,
    )

    # Step 2: Agent and environment construction
    logger.info("Building agent for task: %s", config.task)
    agent = make_agent(config)

    # Step 3: Checkpoint loading
    load_checkpoint(agent, args.from_checkpoint)

    # Steps 4-5: Evaluation loop with logging
    run_evaluation(
        agent=agent,
        make_env=bind(make_env, config),
        make_logger_fn=bind(make_logger, config),
        args=args,
    )

    logger.info("Evaluation finished. Results in: %s", logdir)


if __name__ == "__main__":
    main()
