# ruff: noqa: INP001
"""Compare a tabular Q-learning policy with random actions."""

from __future__ import annotations

import sys
from contextlib import closing
from statistics import mean
from typing import TYPE_CHECKING

import gymnasium as gym

from duckietown_machine_learning.reinforcement_learning.q_learning import (
    TabularQLearning,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_TRAIN_SEED = 7
_EVALUATION_SEEDS = range(17, 37)


def _train(env: gym.Env, learner: TabularQLearning) -> None:
    for episode in range(600):
        state, _ = env.reset(seed=_TRAIN_SEED if episode == 0 else None)
        epsilon = max(0.05, 0.9 - episode / 500)
        while True:
            action = learner.act(int(state), epsilon=epsilon)
            following, reward, terminated, truncated, _ = env.step(action)
            learner.update(
                int(state),
                action,
                float(reward),
                int(following),
                terminated=terminated,
            )
            state = following
            if terminated or truncated:
                break


def _evaluate(
    env: gym.Env,
    choose: Callable[[int], int],
) -> tuple[float, int]:
    returns = []
    goals = 0
    for seed in _EVALUATION_SEEDS:
        state, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            state, reward, terminated, truncated, _ = env.step(
                choose(int(state)),
            )
            total += float(reward)
            if terminated or truncated:
                goals += int(terminated)
                returns.append(total)
                break
    return mean(returns), goals


def main() -> None:
    """Train and evaluate on the same task as the random baseline."""
    with closing(gym.make("CliffWalking-v1", max_episode_steps=200)) as env:
        observations, actions = env.observation_space, env.action_space
        if not isinstance(observations, gym.spaces.Discrete) or not isinstance(
            actions, gym.spaces.Discrete,
        ):
            message = "Expected discrete observations and actions."
            raise TypeError(message)
        learner = TabularQLearning(
            int(observations.n),
            int(actions.n),
            learning_rate=0.25,
            seed=_TRAIN_SEED,
        )
        _train(env, learner)
        actions.seed(_EVALUATION_SEEDS.start)
        for label, choose in (
            ("Random", lambda _: int(actions.sample())),
            ("Tabular Q-learning", learner.act),
        ):
            score, goals = _evaluate(env, choose)
            sys.stdout.write(
                f"{label}: mean return {score:.2f}; reached the goal in "
                f"{goals}/{len(_EVALUATION_SEEDS)} episodes.\n",
            )


if __name__ == "__main__":
    main()
