"""
Environment factory functions for DreamerV3 evaluation.

Constructs and wraps environments matching the configuration used during
training. Environment wrappers are applied identically to training to ensure
the agent receives observations in the expected format.

Supported environment suites:
  - atari / atari100k: Atari games via ALE
  - dmc: DeepMind Control Suite
  - crafter: Crafter environment
  - gym: OpenAI Gym / Gymnasium environments
  - dummy: Dummy environment for testing

Source reference: dreamerv3/main.py:L212-258
"""

import importlib
from typing import Any, Dict

import elements
import embodied
import numpy as np


def make_env(config: elements.Config, index: int, **overrides: Any) -> embodied.Env:
    """Construct a single environment instance from the config.

    Parses the task name to determine the environment suite, instantiates
    the appropriate environment class, and applies standard wrappers.

    Args:
        config: Full configuration with task and env-specific settings.
        index: Environment replica index (used for seeding).
        **overrides: Additional keyword arguments passed to the env constructor.

    Returns:
        Wrapped embodied.Env instance ready for evaluation.

    Raises:
        KeyError: If the environment suite is not recognized.
    """
    suite, task = config.task.split("_", 1)
    if suite == "memmaze":
        from embodied.envs import from_gym
        import memory_maze  # noqa: F401

    ctor = {
        "dummy": "embodied.envs.dummy:Dummy",
        "gym": "embodied.envs.from_gym:FromGym",
        "dm": "embodied.envs.from_dmenv:FromDM",
        "crafter": "embodied.envs.crafter:Crafter",
        "dmc": "embodied.envs.dmc:DMC",
        "atari": "embodied.envs.atari:Atari",
        "atari100k": "embodied.envs.atari:Atari",
        "dmlab": "embodied.envs.dmlab:DMLab",
        "minecraft": "embodied.envs.minecraft:Minecraft",
        "loconav": "embodied.envs.loconav:LocoNav",
        "pinpad": "embodied.envs.pinpad:PinPad",
        "langroom": "embodied.envs.langroom:LangRoom",
        "procgen": "embodied.envs.procgen:ProcGen",
        "bsuite": "embodied.envs.bsuite:BSuite",
        "memmaze": lambda task, **kw: from_gym.FromGym(
            f"MemoryMaze-{task}-v0", **kw
        ),
    }[suite]

    if isinstance(ctor, str):
        module, cls = ctor.split(":")
        module = importlib.import_module(module)
        ctor = getattr(module, cls)

    kwargs = config.env.get(suite, {})
    kwargs.update(overrides)
    if kwargs.pop("use_seed", False):
        kwargs["seed"] = hash((config.seed, index)) % (2**32 - 1)
    if kwargs.pop("use_logdir", False):
        kwargs["logdir"] = elements.Path(config.logdir) / f"env{index}"

    env = ctor(task, **kwargs)
    return wrap_env(env, config)


def wrap_env(env: embodied.Env, config: elements.Config) -> embodied.Env:
    """Apply standard wrappers to an environment.

    Applies the same wrapper stack used during training:
      1. NormalizeAction - normalizes continuous action spaces to [-1, 1]
      2. UnifyDtypes - ensures consistent observation dtypes
      3. CheckSpaces - validates observation/action space contracts
      4. ClipAction - clips continuous actions to valid range

    Args:
        env: Raw environment instance.
        config: Configuration (currently unused but kept for API compatibility).

    Returns:
        Wrapped environment with standardized spaces.
    """
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env
