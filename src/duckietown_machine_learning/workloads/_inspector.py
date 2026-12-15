"""Bounded, read-only telemetry for the Gym Network Inspector."""

from __future__ import annotations

import base64
import json
import logging
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from torch import Tensor
    from torch.optim import Optimizer
    from torch.utils.hooks import RemovableHandle

    from ._duckiematrix import _Step

_LOGGER = logging.getLogger(__name__)
_INTERVAL = 0.25
_MAX_UNITS = 256
_GRAPH_UNITS = 5
_DETAIL_UNITS = 1024
_DETAIL_GRAPH_UNITS = 16
_MAX_FRAME_BYTES = 3 * 1024 * 1024
_UPDATE_HISTORY = 120
_DECISION_HISTORY = 1024

type _Parameters = dict[str, dict[str, tuple[Tensor, Tensor | None]]]


@dataclass(frozen=True, slots=True)
class _Decision:
    slot: int
    step: int
    revision: int
    time_s: float
    features: Tensor
    activations: dict[str, dict[str, Tensor]]
    parameters: _Parameters
    frame: NDArray[np.uint8] | None
    action: int | list[float]
    wheels: list[float]
    source: str
    strategy: str
    override: tuple[Tensor, str, str] | None


@dataclass(frozen=True, slots=True)
class _Transition:
    decision: _Decision
    outcome: dict[str, int | float | bool | None]


@dataclass(frozen=True, slots=True)
class _Update:
    revision: int
    time_s: float
    losses: dict[str, float]
    gradient_max: Tensor
    weight_max_by_group: list[Tensor]


@dataclass(frozen=True, slots=True)
class _Published:
    slot: int
    step: int
    time_s: float
    size: int


class _Inspector:
    def __init__(  # noqa: PLR0913
        self, directory: Path, run: str, algorithm: str, *,
        rate: int | None = None, history_mib: int | None = None,
        detail: bool = False,
    ) -> None:
        self._directory = directory
        self._session = uuid4().hex
        self._decision_version = 1
        self._run = run
        self._algorithm = algorithm
        self._decision_interval = 1 / rate if rate is not None else None
        history_mib = 128 if history_mib is None else history_mib
        self._history_bytes = history_mib * 1024**2
        self._activation_units = _DETAIL_UNITS if detail else _MAX_UNITS
        self._graph_units = _DETAIL_GRAPH_UNITS if detail else _GRAPH_UNITS
        self._networks: list[dict[str, object]] = []
        self._hooks: list[RemovableHandle] = []
        self._queue: Queue[_Transition | _Update] = Queue(maxsize=2)
        self._finished = Event()
        self._worker: Thread | None = None
        self._slot: int | None = None
        self._features: Tensor | None = None
        self._activations: dict[str, dict[str, Tensor]] = {}
        self._parameters: _Parameters = {}
        self._override: tuple[Tensor, str, str] | None = None
        self._source = "learner"
        self._strategy = "deterministic policy"
        self._step = 0
        self._revision = 0
        self._replica_count = 0
        self._cursor = 0
        self._sampled_at = self._next_decision = self._next_update = 0.0

    def network(
        self,
        key: str,
        label: str,
        output: str,
        model: nn.Sequential,
        *,
        decision: bool = True,
    ) -> None:
        """Describe the layers and hook only decision networks."""
        layers = []
        for name, layer in model.named_children():
            entry: dict[str, object] = {
                "id": name,
                "type": type(layer).__name__,
            }
            if isinstance(layer, nn.Linear):
                entry.update(
                    inputs=layer.in_features, outputs=layer.out_features,
                )
            layers.append(entry)
            if decision:
                self._hooks.append(
                    layer.register_forward_hook(
                        self._activation_hook(key, name),
                    ),
                )
        self._networks.append(
            {"id": key, "label": label, "output": output, "layers": layers},
        )

    def _activation_hook(
        self,
        network: str,
        layer: str,
    ) -> Callable[[nn.Module, tuple[object, ...], Tensor], None]:
        def capture(
            module: nn.Module, _inputs: tuple[object, ...], output: Tensor,
        ) -> None:
            slot = self._slot
            if slot is not None:
                values = output.detach()[slot, :self._activation_units].clone()
                self._activations.setdefault(network, {})[layer] = values
                if isinstance(module, nn.Linear):
                    count = self._graph_units
                    weight = module.weight.detach()
                    weights = weight[:count, :count].clone()
                    bias = module.bias
                    self._parameters.setdefault(network, {})[layer] = (
                        weights,
                        bias.detach()[:count].clone()
                        if bias is not None else None,
                    )

        return capture

    def start(
        self,
        environments: Sequence[dict[str, object]],
        observation: tuple[int, int, int] | dict[str, object],
        action_space: str,
        action_mapping: str,
    ) -> None:
        typed = isinstance(observation, dict)
        self._decision_version = 2 if typed else 1
        inputs = (
            {"observation": observation} if typed
            else {"feature_shape": observation}
        )
        self._replica_count = len(environments)
        self._episode = np.zeros(self._replica_count, dtype=np.int64)
        self._episode_step = np.zeros(self._replica_count, dtype=np.int64)
        self._return = np.zeros(self._replica_count, dtype=np.float64)
        self._progress = np.zeros(self._replica_count, dtype=np.float64)
        self._measured = np.zeros(self._replica_count, dtype=np.bool_)
        try:
            self._write(
                "session",
                {
                    "schema_version": 4 if typed else 2,
                    "session": self._session,
                    "run": self._run,
                    "algorithm": self._algorithm,
                    "environments": list(environments),
                    "networks": self._networks,
                    **inputs,
                    "action_space": action_space,
                    "action_mapping": action_mapping,
                    "history": self._history_bytes > 0,
                },
            )
        except (OSError, ValueError) as error:
            _LOGGER.warning("Could not start Gym inspection: %s", error)
            return
        self._worker = Thread(target=self._publish, daemon=True)
        self._worker.start()

    @property
    def sampling(self) -> bool:
        return self._slot is not None

    def prepare(self, observations: Tensor) -> None:
        self._step += 1
        if self._worker is None or self._finished.is_set():
            return
        now = monotonic()
        if now < self._next_decision:
            return
        self._sampled_at = now
        self._next_decision = now + (self._decision_interval or _INTERVAL)
        self._slot = self._cursor
        self._cursor = (self._cursor + 1) % self._replica_count
        self._features = observations[self._slot].detach().clone()

    def behavior(
        self,
        source: str,
        strategy: str,
        *,
        override: Tensor | None = None,
        override_source: str = "expert",
        override_strategy: str = "expert override",
    ) -> None:
        slot = self._slot
        if slot is None:
            return
        self._source, self._strategy = source, strategy
        if override is not None:
            self._override = (
                override[slot].detach().clone(),
                override_source,
                override_strategy,
            )

    def capture(
        self,
        frames: NDArray[np.uint8],
        actions: Tensor,
        commands: Tensor,
        inactive: Tensor | None,
    ) -> _Decision | None:
        """Copy borrowed inputs before stepping and disarm the hooks."""
        slot, features = self._slot, self._features
        if slot is None or features is None:
            return None
        self._slot = self._features = None
        activations, self._activations = self._activations, {}
        parameters, self._parameters = self._parameters, {}
        override, self._override = self._override, None
        if inactive is not None and inactive[slot]:
            return None
        frame = frames[slot]
        return _Decision(
            slot,
            self._step,
            self._revision,
            self._sampled_at,
            features,
            activations,
            parameters,
            frame.copy() if frame.nbytes <= _MAX_FRAME_BYTES else None,
            actions[slot].tolist(),
            commands[slot].tolist(),
            self._source,
            self._strategy,
            override,
        )

    def reset_episodes(self) -> None:
        """Track a fresh episode for every environment."""
        if self._worker is not None and not self._finished.is_set():
            self._reset_outcomes(slice(None))

    def _reset_outcomes(self, rows: slice | NDArray[np.bool_]) -> None:
        self._episode[rows] += 1
        self._episode_step[rows] = 0
        self._return[rows] = 0
        self._progress[rows] = 0
        self._measured[rows] = False

    def complete(
        self, decision: _Decision | None, step: _Step, inactive: Tensor | None,
    ) -> None:
        """Track active transitions and attach the sampled outcome."""
        if self._worker is None or self._finished.is_set():
            return
        reset = step.reset_mask
        self._reset_outcomes(reset)
        active = ~reset
        if inactive is not None:
            active &= ~inactive.numpy()
        self._episode_step[active] += 1
        self._return[active] += step.rewards[active]
        if (progress := step.lane_progress_m) is not None:
            measured = active & np.isfinite(progress)
            self._progress[measured] += progress[measured]
            self._measured |= measured
        if decision is not None and active[decision.slot]:
            slot = decision.slot
            distance = progress[slot] if progress is not None else np.nan
            self._offer(_Transition(decision, {
                "episode": int(self._episode[slot]),
                "episode_step": int(self._episode_step[slot]),
                "reward": float(step.rewards[slot]),
                "episode_return": float(self._return[slot]),
                "lane_progress_m": (
                    float(distance) if np.isfinite(distance) else None
                ),
                "episode_progress_m": (
                    float(self._progress[slot])
                    if self._measured[slot] else None
                ),
                "terminated": bool(step.terminated[slot]),
                "truncated": bool(step.truncated[slot]),
            }))

    def optimized(
        self,
        optimizer: Optimizer,
        losses: dict[str, float],
        gradient_max: Tensor,
    ) -> None:
        self._revision += 1
        if self._worker is None or self._finished.is_set():
            return
        now = monotonic()
        if now < self._next_update:
            return
        self._next_update = now + _INTERVAL
        weights = []
        for group in optimizer.param_groups:
            maxima = [
                parameter.detach().abs().amax()
                for parameter in group["params"]
                if parameter.numel()
            ]
            if maxima:
                weights.append(torch.stack(maxima).amax())
        self._offer(
            _Update(self._revision, now, losses, gradient_max, weights),
        )

    def _offer(self, payload: _Transition | _Update) -> None:
        try:
            self._queue.put_nowait(payload)
        except Full:
            with suppress(Empty):
                self._queue.get_nowait()
            self._queue.put_nowait(payload)

    def _write(self, name: str, payload: object) -> None:
        target = self._directory / f"{name}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8",
        )
        temporary.replace(target)

    def _retain(
        self, item: _Decision, history: deque[_Published], total: int,
    ) -> int:
        latest = self._directory / f"decision-{item.slot}.json"
        size = latest.stat().st_size
        while history and (
            total + size > self._history_bytes
            or len(history) >= _DECISION_HISTORY
        ):
            expired = history.popleft()
            name = f"sample-{expired.slot}-{expired.step}.json"
            (self._directory / name).unlink()
            total -= expired.size
        if size <= self._history_bytes:
            # Retain this inode when the latest file is replaced.
            path = self._directory / f"sample-{item.slot}-{item.step}.json"
            path.hardlink_to(latest)
            history.append(_Published(item.slot, item.step, item.time_s, size))
            total += size
        self._write("history", {
            "schema_version": 1,
            "session": self._session,
            "samples": [
                {
                    "slot": entry.slot, "step": entry.step,
                    "time_s": entry.time_s,
                }
                for entry in history
            ],
        })
        return total

    def _publish(self) -> None:
        updates: deque[dict[str, object]] = deque(maxlen=_UPDATE_HISTORY)
        history: deque[_Published] = deque()
        history_size = 0
        while not self._finished.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                if isinstance(item, _Transition):
                    decision = self._decision_json(item.decision)
                    decision["outcome"] = item.outcome
                    self._write(
                        f"decision-{item.decision.slot}", decision,
                    )
                    if self._history_bytes:
                        history_size = self._retain(
                            item.decision, history, history_size,
                        )
                else:
                    updates.append(
                        {
                            "model_revision": item.revision,
                            "time_s": item.time_s,
                            "losses": item.losses,
                            "gradient_max": item.gradient_max.item(),
                            "weight_max_by_group": [
                                weight.item()
                                for weight in item.weight_max_by_group
                            ],
                        },
                    )
                    self._write(
                        "updates",
                        {
                            "schema_version": 1,
                            "session": self._session,
                            "updates": list(updates),
                        },
                    )
            except (OSError, RuntimeError, ValueError) as error:
                _LOGGER.warning("Gym inspection stopped publishing: %s", error)
                self._finished.set()
                return

    def _decision_json(self, item: _Decision) -> dict[str, object]:
        source, strategy = item.source, item.strategy
        if item.override is not None:
            applied, alternate_source, alternate_strategy = item.override
            if applied.item():
                source, strategy = alternate_source, alternate_strategy
        frame = None
        if item.frame is not None:
            frame = {
                "width": item.frame.shape[1],
                "height": item.frame.shape[0],
                "rgb": base64.b64encode(item.frame.tobytes()).decode("ascii"),
            }
        return {
            "schema_version": self._decision_version,
            "session": self._session,
            "slot": item.slot,
            "step": item.step,
            "model_revision": item.revision,
            "time_s": item.time_s,
            "features": item.features.tolist(),
            "activations": {
                network: {
                    layer: values.tolist() for layer, values in layers.items()
                }
                for network, layers in item.activations.items()
            },
            "parameters": {
                network: {
                    layer: {
                        "weights": weights.tolist(),
                        "bias": bias.tolist() if bias is not None else None,
                    }
                    for layer, (weights, bias) in layers.items()
                }
                for network, layers in item.parameters.items()
            },
            "frame": frame,
            "action": item.action,
            "wheel_requests": item.wheels,
            "source": source,
            "strategy": strategy,
        }

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._finished.set()
        if self._worker is not None:
            self._worker.join(timeout=0.25)
