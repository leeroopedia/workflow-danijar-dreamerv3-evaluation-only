"""
Evaluation episode collection loop for DreamerV3.

Runs the pretrained agent policy in eval mode across parallel environments,
collecting episode statistics (scores, lengths, reward rates). No training
or gradient updates occur. The driver steps environments and queries the
agent policy, while callbacks aggregate per-episode metrics.

Source reference: embodied/run/eval_only.py:L9-76
"""

import logging
from collections import defaultdict
from functools import partial as bind
from typing import Any, Callable, Dict, List

import elements
import embodied
import numpy as np

logger = logging.getLogger(__name__)


def run_evaluation(
    agent: Any,
    make_env: Callable,
    make_logger_fn: Callable,
    args: elements.Config,
) -> None:
    """Run the evaluation loop collecting episodes from a pretrained agent.

    Sets up parallel environments via Driver, registers per-step callbacks
    for episode tracking, and runs the policy until the step limit is reached.
    Evaluation metrics are periodically written to the configured logger outputs.

    Args:
        agent: DreamerV3 agent with loaded checkpoint parameters.
        make_env: Factory function that creates an environment given an index.
        make_logger_fn: Factory function that creates an elements.Logger.
        args: Run arguments including envs, steps, log_every, debug, etc.
    """
    eval_logger = make_logger_fn()

    logdir = elements.Path(args.logdir)
    logdir.mkdir()
    logger.info("Logdir: %s", logdir)

    step = eval_logger.step
    usage = elements.Usage(**args.usage)
    agg = elements.Agg()
    epstats = elements.Agg()
    episodes: Dict[int, elements.Agg] = defaultdict(elements.Agg)
    should_log = elements.when.Clock(args.log_every)
    policy_fps = elements.FPS()

    @elements.timer.section("logfn")
    def logfn(tran: Dict[str, np.ndarray], worker: int) -> None:
        """Per-step callback that tracks episode statistics.

        Accumulates reward sums (score), episode length, and per-key metrics
        for each environment worker. On episode completion (is_last), results
        are flushed to the logger.
        """
        episode = episodes[worker]
        tran["is_first"] and episode.reset()
        episode.add("score", tran["reward"], agg="sum")
        episode.add("length", 1, agg="sum")
        episode.add("rewards", tran["reward"], agg="stack")
        for key, value in tran.items():
            isimage = (value.dtype == np.uint8) and (value.ndim == 3)
            if isimage and worker == 0:
                episode.add(f"policy_{key}", value, agg="stack")
            elif key.startswith("log/"):
                assert value.ndim == 0, (key, value.shape, value.dtype)
                episode.add(key + "/avg", value, agg="avg")
                episode.add(key + "/max", value, agg="max")
                episode.add(key + "/sum", value, agg="sum")
        if tran["is_last"]:
            result = episode.result()
            eval_logger.add(
                {
                    "score": result.pop("score"),
                    "length": result.pop("length"),
                },
                prefix="episode",
            )
            rew = result.pop("rewards")
            if len(rew) > 1:
                result["reward_rate"] = (
                    np.abs(rew[1:] - rew[:-1]) >= 0.01
                ).mean()
            epstats.add(result)

    # Set up parallel environment driver
    fns = [bind(make_env, i) for i in range(args.envs)]
    driver = embodied.Driver(fns, parallel=(not args.debug))
    driver.on_step(lambda tran, _: step.increment())
    driver.on_step(lambda tran, _: policy_fps.step())
    driver.on_step(logfn)

    # Run evaluation loop
    logger.info("Starting evaluation with %d parallel environments", args.envs)
    policy = lambda *a: agent.policy(*a, mode="eval")
    driver.reset(agent.init_policy)

    while step < args.steps:
        driver(policy, steps=10)
        if should_log(step):
            eval_logger.add(agg.result())
            eval_logger.add(epstats.result(), prefix="epstats")
            eval_logger.add(usage.stats(), prefix="usage")
            eval_logger.add({"fps/policy": policy_fps.result()})
            eval_logger.add({"timer": elements.timer.stats()["summary"]})
            eval_logger.write()

    logger.info("Evaluation complete")
    eval_logger.close()
