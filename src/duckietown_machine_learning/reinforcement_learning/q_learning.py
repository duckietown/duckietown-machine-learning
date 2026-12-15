"""Online Q-learning for finite, discrete state and action spaces.

References:
    - Watkins and Dayan, Q-learning (1992):
      https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html
    - Pardo et al., Time Limits in Reinforcement Learning (2018):
      https://proceedings.mlr.press/v80/pardo18a.html

"""

from __future__ import annotations

from math import isfinite
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


class TabularQLearning:
    """Keep one Q-value per state and action, without Torch."""

    def __init__(
        self,
        state_count: int,
        action_count: int,
        *,
        learning_rate: float = 0.2,
        gamma: float = 0.95,
        seed: int | None = None,
    ) -> None:
        """Initialize a zero-valued table and seed exploration."""
        if (
            type(state_count) is not int
            or state_count < 1
            or type(action_count) is not int
            or action_count < 1
        ):
            message = "State and action counts must be positive integers."
            raise ValueError(message)
        if not 0 < learning_rate <= 1 or not 0 <= gamma <= 1:
            message = "Use 0 < learning_rate <= 1 and 0 <= gamma <= 1."
            raise ValueError(message)
        self._table = [[0.0] * action_count for _ in range(state_count)]
        self._action_count = action_count
        self._learning_rate = learning_rate
        self._gamma = gamma
        self._rng = Random(seed)  # noqa: S311

    def _row(self, state: int) -> list[float]:
        if type(state) is not int or not 0 <= state < len(self._table):
            message = f"State index is outside the Q-table: {state}."
            raise ValueError(message)
        return self._table[state]

    def action_values(self, state: int) -> tuple[float, ...]:
        """Read a state's action values in zero-based action order."""
        return tuple(self._row(state))

    def act(self, state: int, *, epsilon: float = 0) -> int:
        """Choose a greedy action or a random one for exploration."""
        row = self._row(state)
        if not 0 <= epsilon <= 1:
            message = "Epsilon must be between zero and one."
            raise ValueError(message)
        if epsilon and self._rng.random() < epsilon:
            return self._rng.randrange(self._action_count)
        return row.index(max(row))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        *,
        terminated: bool,
    ) -> None:
        """Update from one transition; time limits still bootstrap."""
        row = self._row(state)
        following = self._row(next_state)
        if type(action) is not int or not 0 <= action < self._action_count:
            message = f"Action index is outside the Q-table: {action}."
            raise ValueError(message)
        bootstrap = 0 if terminated else self._gamma * max(following)
        target = reward + bootstrap
        previous = row[action]
        value = previous + self._learning_rate * (target - previous)
        if not isfinite(value):
            message = "The transition would produce a non-finite Q-value."
            raise ValueError(message)
        row[action] = value

    def state_dict(self) -> dict[str, list[list[float]]]:
        """Copy the table for JSON serialization, without RNG state."""
        return {"values": [row.copy() for row in self._table]}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore finite values in the same state and action order."""
        values = state.get("values")
        message = "Saved Q-values must be finite and match the table shape."
        if not isinstance(values, list) or len(values) != len(self._table):
            raise ValueError(message)
        table: list[list[float]] = []
        for row in values:
            if not isinstance(row, list) or len(row) != self._action_count:
                raise ValueError(message)
            if not all(
                type(value) in (float, int) and isfinite(value)
                for value in row
            ):
                raise ValueError(message)
            table.append([float(value) for value in row])
        self._table = table
