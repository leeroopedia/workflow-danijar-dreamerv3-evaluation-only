"""
Agent construction for DreamerV3 evaluation.

Builds a DreamerV3 agent instance by briefly creating a temporary environment
to extract observation and action spaces, then initializing the full agent
architecture. The agent parameters are random at this point and will be
overwritten by checkpoint loading.

Source reference: dreamerv3/main.py:L127-149
"""

import elements
import embodied

from ..environment.factory import make_env


def make_agent(config: elements.Config) -> "Agent":
    """Construct a DreamerV3 agent matching the given config.

    Creates a temporary environment to determine observation and action spaces,
    then builds the agent with the full architecture (RSSM world model, encoder,
    decoder, policy, value heads). The temporary environment is closed after
    space extraction.

    Args:
        config: Full configuration with agent architecture and environment settings.

    Returns:
        Initialized DreamerV3 Agent with random parameters.
    """
    from dreamerv3.agent import Agent

    env = make_env(config, 0)
    notlog = lambda k: not k.startswith("log/")
    obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    env.close()

    if config.random_agent:
        return embodied.RandomAgent(obs_space, act_space)

    return Agent(
        obs_space,
        act_space,
        elements.Config(
            **config.agent,
            logdir=config.logdir,
            seed=config.seed,
            jax=config.jax,
            batch_size=config.batch_size,
            batch_length=config.batch_length,
            replay_context=config.replay_context,
            report_length=config.report_length,
            replica=config.replica,
            replicas=config.replicas,
        ),
    )
