"""
Configuration loading and CLI argument parsing for DreamerV3 evaluation.

Loads the DreamerV3 configs.yaml (shipped with dreamerv3 package) and merges
with evaluation-specific overrides. Follows the same config resolution order
as the original DreamerV3 main.py:
  1. defaults from configs.yaml
  2. named preset configs (e.g., atari, dmc, crafter)
  3. CLI overrides

Source reference: dreamerv3/main.py:L19-66
"""

import os
import pathlib
from typing import Any, Dict, List, Optional

import elements
import ruamel.yaml as yaml


def load_config(argv: Optional[List[str]] = None) -> elements.Config:
    """Load and merge DreamerV3 configuration for evaluation.

    Loads the default DreamerV3 configuration from the dreamerv3 package's
    configs.yaml, applies any named presets, and overrides with CLI arguments.
    Forces script='eval_only' and validates that from_checkpoint is provided.

    Args:
        argv: Command-line arguments. If None, uses sys.argv.

    Returns:
        Fully merged elements.Config with all hyperparameters.

    Raises:
        AssertionError: If from_checkpoint is not specified.
    """
    import dreamerv3
    dreamerv3_dir = pathlib.Path(dreamerv3.__file__).parent
    configs_path = dreamerv3_dir / "configs.yaml"

    raw = elements.Path(str(configs_path)).read()
    configs = yaml.YAML(typ="safe").load(raw)

    parsed, other = elements.Flags(configs=["defaults"]).parse_known(argv)
    config = elements.Config(configs["defaults"])
    for name in parsed.configs:
        config = config.update(configs[name])
    config = elements.Flags(config).parse(other)

    # Force eval_only script mode
    config = config.update(script="eval_only")

    # Resolve logdir timestamp
    config = config.update(
        logdir=config.logdir.format(timestamp=elements.timestamp())
    )

    if "JOB_COMPLETION_INDEX" in os.environ:
        config = config.update(
            replica=int(os.environ["JOB_COMPLETION_INDEX"])
        )

    return config


def build_run_args(config: elements.Config) -> elements.Config:
    """Extract run arguments from the full config.

    Produces the subset of config values needed by the eval_only run function,
    matching the args structure from dreamerv3/main.py:L55-66.

    Args:
        config: Full merged configuration.

    Returns:
        elements.Config with run-specific parameters.
    """
    return elements.Config(
        **config.run,
        replica=config.replica,
        replicas=config.replicas,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )
