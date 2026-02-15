"""
Logger factory for DreamerV3 evaluation.

Constructs an elements.Logger with the configured output backends.
Supports JSONL, TensorBoard, WandB, Scope, and Expa outputs.

Source reference: dreamerv3/main.py:L152-180
"""

import logging
from typing import List

import elements

logger = logging.getLogger(__name__)


def make_logger(config: elements.Config) -> elements.Logger:
    """Create a logger with configured output backends.

    Initializes a step counter and attaches output writers based on the
    config.logger.outputs list. The action repeat multiplier is extracted
    from environment-specific config to ensure correct step counting.

    Args:
        config: Full configuration with logger and env settings.

    Returns:
        Configured elements.Logger instance.
    """
    step = elements.Counter()
    logdir = config.logdir
    multiplier = config.env.get(
        config.task.split("_")[0], {}
    ).get("repeat", 1)

    outputs: List = []
    outputs.append(
        elements.logger.TerminalOutput(config.logger.filter, "Eval")
    )

    for output in config.logger.outputs:
        if output == "jsonl":
            outputs.append(
                elements.logger.JSONLOutput(logdir, "metrics.jsonl")
            )
            outputs.append(
                elements.logger.JSONLOutput(logdir, "scores.jsonl", "episode/score")
            )
        elif output == "tensorboard":
            outputs.append(
                elements.logger.TensorBoardOutput(logdir, config.logger.fps)
            )
        elif output == "wandb":
            name = "/".join(logdir.split("/")[-4:])
            outputs.append(elements.logger.WandBOutput(name))
        elif output == "scope":
            outputs.append(
                elements.logger.ScopeOutput(elements.Path(logdir))
            )
        else:
            raise NotImplementedError(f"Unknown logger output: {output}")

    return elements.Logger(step, outputs, multiplier)
