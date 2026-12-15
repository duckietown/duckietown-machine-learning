"""Test training, checkpoint execution, and feedback handling."""

from __future__ import annotations

import sys
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from json import dumps, loads
from math import sqrt
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torch import nn
from torchrl.data import LazyTensorStorage, ReplayBuffer

from duckietown_machine_learning.lane_following import (
    ForwardOnlyLimits,
    LaneSample,
    MotionSafetyError,
    PhysicalLaneFollower,
    PlanarPose,
    WheelCalibration,
)
from duckietown_machine_learning.reinforcement_learning.ddpg import DDPG
from duckietown_machine_learning.workloads import (
    _ALGORITHMS,
    _learning,
    _matrix_learning,
    _realtime,
)
from duckietown_machine_learning.workloads.__main__ import main
from duckietown_machine_learning.workloads._duckiematrix import (
    _connect_engines,
    _EngineGroup,
    _environments,
    _Step,
)
from duckietown_machine_learning.workloads._inspector import _Inspector
from duckietown_machine_learning.workloads._learning import (
    _evaluate,
    _make_learner,
    _TrainingCounts,
)
from duckietown_machine_learning.workloads._matrix_learning import (
    _MatrixTask,
    _ObservationEncoder,
    _SimulationRun,
    _train_checkpoint,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _frames(*levels: int) -> NDArray[np.uint8]:
    pixels = np.array(levels, dtype=np.uint8)
    frames = pixels.reshape(-1, 1, 1, 1)
    return np.repeat(frames, 3, axis=3)


def _synchronized_engine_step(
    actions: NDArray[np.float32],
    *,
    barrier: Barrier,
) -> tuple[
    NDArray[np.uint8],
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.bool_],
    dict[str, NDArray[np.bool_]],
]:
    barrier.wait()
    replica_count = len(actions)
    inactive = np.zeros(replica_count, dtype=np.bool_)
    return (
        np.zeros((replica_count, 1, 1, 3), dtype=np.uint8),
        actions[:, 0],
        inactive,
        inactive,
        {"reset_mask": actions[:, 0] < 0},
    )


def test_mixed_engine_sizes_keep_order_and_step_concurrently() -> None:
    """Keep replica rows in Engine order across reset and step."""
    first_engine, second_engine = Mock(num_envs=2), Mock(num_envs=1)
    first_engine.reset.return_value = (_frames(10, 20), {})
    second_engine.reset.return_value = (_frames(30), {})
    barrier = Barrier(2, timeout=5)
    synchronized_step = partial(
        _synchronized_engine_step,
        barrier=barrier,
    )
    first_engine.step.side_effect = second_engine.step.side_effect = (
        synchronized_step
    )
    pose_choices = [{"x": 0.88, "y": 0.177, "yaw": 0.0}]
    actions = np.array([[0.5, 1], [0.25, 0], [-0.25, 0]], dtype=np.float32)
    with ThreadPoolExecutor(max_workers=2) as workers:
        environments = _EngineGroup((first_engine, second_engine), workers)
        initial_observations = environments.reset(7, pose_choices)
        result = environments.step(actions)
    np.testing.assert_array_equal(
        initial_observations[:, 0, 0, 0],
        [10, 20, 30],
    )
    for engine in (first_engine, second_engine):
        engine.reset.assert_called_once_with(
            seed=7,
            options={"pose_choices": pose_choices},
        )
    np.testing.assert_array_equal(
        first_engine.step.call_args.args[0],
        actions[:2],
    )
    np.testing.assert_array_equal(
        second_engine.step.call_args.args[0],
        actions[2:],
    )
    np.testing.assert_array_equal(result.rewards, [0.5, 0.25, -0.25])
    np.testing.assert_array_equal(result.reset_mask, [False, False, True])


def test_inspection_matches_prior_frames_and_skips_reset_rows(
    tmp_path: Path,
) -> None:
    """Keep distinct Engine rows aligned with their own forward pass."""
    first, second = Mock(num_envs=2), Mock(num_envs=1)
    first.vehicle_names = ["duck", "duck-other"]
    second.vehicle_names = ["duck"]
    first.reset.return_value = (_frames(10, 20), {})
    second.reset.return_value = (_frames(30), {})
    time_limit = 3

    def reply(
        actions: NDArray[np.float32], *, level: int, reset_middle: bool,
    ) -> tuple:
        flags = np.zeros(len(actions), dtype=bool)
        reset = flags.copy()
        terminal, truncated = flags.copy(), flags.copy()
        metadata: dict = {"reset_mask": reset}
        if reset_middle:
            reset[1] = True
            terminal[0] = first.step.call_count == 1
            rewards = [-1.0, 0.0]
        else:
            count = second.step.call_count
            truncated[0] = count == time_limit
            rewards = [2.5]
            metadata["lane_progress_m"] = np.array([
                0.125 if count == 1 else -0.25,
            ])
        return (
            _frames(*([level] * len(actions))),
            np.array(rewards, dtype=np.float32), terminal, truncated, metadata,
        )

    first.step.side_effect = partial(reply, level=40, reset_middle=True)
    second.step.side_effect = partial(reply, level=70, reset_middle=False)
    inspector = _Inspector(tmp_path, "lane", "dqn")
    table = ((0.25, 0.5), (0.8, 0.7))
    try:
        with (
            ThreadPoolExecutor(max_workers=2) as workers,
            patch(
                "duckietown_machine_learning.workloads._inspector._INTERVAL",
                0.0,
            ),
        ):
            group = _EngineGroup((first, second), workers)
            task = _MatrixTask(
                group, (), table, inspector=inspector,
            )
            learner = _make_learner(
                "dqn", task.shape, "cpu", inspector=inspector,
            )
            inspector.start(
                group.environment_labels([7501, 7502]), (3, 8, 8),
                "discrete", "left/right wheels",
            )
            _evaluate(
                task, learner, 4, task.reset(7), inspector=inspector,
            )
    finally:
        inspector.close()
    info = loads((tmp_path / "session.json").read_text())
    if "replicas" in info:
        pytest.fail("New sessions must not use the legacy environment table.")
    np.testing.assert_equal(info["environments"], [
        {"port": 7501, "environment": 0, "name": "duck"},
        {"port": 7501, "environment": 1, "name": "duck-other"},
        {"port": 7502, "environment": 0, "name": "duck"},
    ])
    if (tmp_path / "decision-1.json").exists():
        pytest.fail("A reset-only row was published as a decision.")
    for slot, step, level, engine in [(0, 1, 10, first), (2, 3, 70, second)]:
        decision = loads((tmp_path / f"decision-{slot}.json").read_text())
        np.testing.assert_equal(decision["step"], step)
        np.testing.assert_equal(
            b64decode(decision["frame"]["rgb"]), bytes([level]) * 3,
        )
        np.testing.assert_allclose(decision["features"], level / 255)
        np.testing.assert_equal(
            decision["action"], np.argmax(decision["activations"]["q"]["4"]),
        )
        np.testing.assert_allclose(
            decision["wheel_requests"],
            engine.step.call_args_list[step - 1].args[0][0],
        )
        np.testing.assert_equal(decision["outcome"], {
            "episode": 1,
            "episode_step": step,
            "reward": -1.0 if slot == 0 else 2.5,
            "episode_return": -1.0 if slot == 0 else 7.5,
            "lane_progress_m": None if slot == 0 else -0.25,
            "episode_progress_m": None if slot == 0 else -0.375,
            "terminated": slot == 0,
            "truncated": slot != 0,
        })


def test_inspection_records_encoded_inputs_not_context_pixels(
    tmp_path: Path,
) -> None:
    """Use the pre-action observation for the policy and its capture."""
    pose = [-0.125, 0.25, 1.0]
    encoder = _ObservationEncoder(
        len(pose),
        Mock(side_effect=[torch.tensor([pose]), torch.zeros(1, len(pose))]),
    )
    group = Mock(spec=_EngineGroup, replica_count=1)
    group.reset.return_value = _frames(10)
    inactive = np.array([False])
    group.step.return_value = _Step(
        _frames(40), np.array([1.0], dtype=np.float32),
        inactive, inactive, inactive,
    )
    environment = {"port": 7501, "environment": 0, "name": "duck"}
    observation: dict[str, object] = {
        "kind": "numeric",
        "fields": [
            {"name": "Offset", "unit": "m"},
            {"name": "Heading error", "unit": "rad"},
            {"name": "Lane detected"},
        ],
        "input_networks": ["policy"],
    }
    inspector = _Inspector(tmp_path, "pose", "bc")
    try:
        task = _MatrixTask(
            group, (), (), inspector=inspector, observation=encoder,
        )
        learner = _make_learner("bc", task.shape, "cpu", inspector=inspector)
        inspector.start([environment], observation, "continuous", "wheels")
        _evaluate(task, learner, 1, task.reset(7), inspector=inspector)
    finally:
        inspector.close()
    session = loads((tmp_path / "session.json").read_text())
    decision = loads((tmp_path / "decision-0.json").read_text())
    np.testing.assert_equal(session["observation"], observation)
    np.testing.assert_equal(decision["features"], pose)
    np.testing.assert_equal(
        b64decode(decision["frame"]["rgb"]), bytes([10]) * 3,
    )
    layer = decision["parameters"]["policy"]["0"]
    actual = decision["activations"]["policy"]["0"][:len(layer["weights"])]
    np.testing.assert_allclose(
        actual, np.array(layer["weights"]) @ pose + layer["bias"], atol=1e-6,
    )


@pytest.mark.parametrize(("detail", "width"), [(False, 5), (True, 16)])
def test_inspection_copies_a_bounded_parameter_preview(
    tmp_path: Path, *, detail: bool, width: int,
) -> None:
    """Keep sampled weights and biases after optimizer updates."""
    layer = nn.Linear(24, 18)
    bias = layer.bias
    if bias is None:
        pytest.fail("The test layer must have a bias.")
    head = nn.Linear(18, 1, bias=False)
    model = nn.Sequential(layer, nn.Tanh(), head)
    inspector = _Inspector(tmp_path, "lane", "ppo", detail=detail)
    inspector.network("actor", "Actor", "Raw action", model)
    inspector.network(
        "target", "Target actor", "Raw action", model, decision=False,
    )
    inspector.start(
        [{"port": 7501, "environment": 0, "name": "duck"}],
        (3, 2, 4), "continuous", "wheels",
    )
    inspector.reset_episodes()
    observations = torch.ones(1, 24)
    frames = _frames(10)
    flags = np.array([False])
    try:
        with torch.no_grad():
            layer.weight.copy_(torch.arange(432).reshape(18, 24))
            bias.copy_(torch.arange(18))
            inspector.prepare(observations)
            model(observations)
            action = torch.zeros(1, 2)
            sample = inspector.capture(frames, action, action, None)
            layer.weight.zero_()
            bias.zero_()
        inspector.complete(sample, _Step(
            frames, np.array([1.0], dtype=np.float32), flags, flags, flags,
        ), None)
    finally:
        inspector.close()
    record = loads((tmp_path / "decision-0.json").read_text())
    parameters = record["parameters"]
    np.testing.assert_equal(parameters["actor"]["0"], {
        "weights": np.arange(432).reshape(18, 24)[:width, :width].tolist(),
        "bias": list(range(width)),
    })
    np.testing.assert_equal(set(parameters), {"actor"})
    np.testing.assert_equal(set(parameters["actor"]), {"0", "2"})
    np.testing.assert_equal(parameters["actor"]["2"]["bias"], None)


def test_inspection_rolls_published_samples_within_the_byte_budget(
    tmp_path: Path,
) -> None:
    """Keep the other replica's latest sample when replay expires."""
    inspector = _Inspector(tmp_path, "lane", "ppo", rate=10, history_mib=1)
    inspector.start(
        [{"port": 7501, "environment": 0}, {"port": 7502, "environment": 0}],
        (3, 1, 1), "continuous", "wheels",
    )
    inspector.reset_episodes()
    published = Event()
    write = inspector._write  # noqa: SLF001

    def observe_write(name: str, payload: object) -> None:
        write(name, payload)
        if name == "history":
            published.set()

    try:
        with (
            patch.object(inspector, "_write", side_effect=observe_write),
            patch(
                "duckietown_machine_learning.workloads._inspector.monotonic",
                side_effect=[100.0, 100.05, 100.12, 100.24],
            ),
        ):
            for step, due in enumerate((True, False, True, True), 1):
                published.clear()
                frames = np.broadcast_to(
                    _frames(step, step + 10), (2, 256, 512, 3),
                )
                inspector.prepare(torch.ones(2, 3))
                outputs = torch.full((2, 2), float(step))
                sample = inspector.capture(frames, outputs, outputs, None)
                np.testing.assert_equal(sample is not None, due)
                if not due:
                    continue
                flags = np.zeros(2, dtype=bool)
                inspector.complete(sample, _Step(
                    frames, np.zeros(2), flags, flags, flags,
                ), None)
                if not published.wait(2):
                    pytest.fail("The captured sample was not published.")
    finally:
        inspector.close()
    archived = list(tmp_path.glob("sample-*.json"))
    np.testing.assert_equal(
        [path.name for path in archived], ["sample-0-4.json"],
    )
    if archived[0].stat().st_size > 1024**2:
        pytest.fail("The rolling history exceeded the requested byte budget.")
    np.testing.assert_equal(
        archived[0].read_bytes(), (tmp_path / "decision-0.json").read_bytes(),
    )
    np.testing.assert_equal(
        loads((tmp_path / "decision-1.json").read_text())["step"], 3,
    )
    history = loads((tmp_path / "history.json").read_text())
    np.testing.assert_equal(history["samples"], [
        {"slot": 0, "step": 4, "time_s": 100.24},
    ])


def test_inspection_starts_new_outcomes_after_resets(tmp_path: Path) -> None:
    """Keep inactive and reset-only rewards out of the totals."""
    frames = _frames(10)
    flags = np.array([False])
    engine = Mock(replica_count=1)
    engine.reset.return_value = frames
    inspector = _Inspector(tmp_path, "lane", "ppo")
    task = _MatrixTask(engine, (), (), inspector=inspector)
    inspector.start(
        [{"port": 7501, "environment": 0, "name": "duck"}],
        (3, 8, 8), "continuous", "wheels",
    )
    try:
        with (
            patch.object(inspector, "_offer") as offered,
            patch(
                "duckietown_machine_learning.workloads._inspector._INTERVAL",
                0.0,
            ),
        ):
            observations = task.reset(7)
            for reward, inactive, reset in (
                (1, False, False), (100, True, False), (2, False, False),
                (100, False, True), (4, False, False),
            ):
                engine.step.return_value = _Step(
                    frames, np.array([reward], dtype=np.float32),
                    flags, flags, np.array([reset]),
                )
                inspector.prepare(observations)
                task.step(torch.zeros(1, 2), inactive=torch.tensor([inactive]))
            inspector.prepare(task.reset(8))
            task.step(torch.zeros(1, 2))
    finally:
        inspector.close()
    outcomes = [args[0].outcome for args, _ in offered.call_args_list]
    np.testing.assert_equal(
        [(row["episode"], row["episode_step"], row["episode_return"])
         for row in outcomes],
        [(1, 1, 1.0), (1, 2, 3.0), (2, 1, 4.0), (3, 1, 4.0)],
    )


@pytest.mark.parametrize("algorithm", ["ppo", "dqn", "dagger"])
def test_live_training_keeps_seeded_actions_and_checkpoint(
    tmp_path: Path, algorithm: str,
) -> None:
    """Check that inspection does not change decisions or learning."""
    plain, inspected = _one_step_engine(20, 30), _one_step_engine(20, 30)
    inspected.environment_labels.return_value = [
        {"port": 7501, "environment": 0, "name": "first"},
        {"port": 7501, "environment": 1, "name": "second"},
    ]
    run = _SimulationRun(
        algorithm, "cpu", "lane", [7501], 8, 7, (),
    )
    table = ((-1., 1.), (1., 1.)) if algorithm == "dqn" else ()
    baseline, with_gui = tmp_path / "baseline.pt", tmp_path / "with_gui.pt"
    inspector = _Inspector(tmp_path, run.run, algorithm)
    with patch.object(
        _matrix_learning, "_environments",
        side_effect=[nullcontext(plain), nullcontext(inspected)],
    ):
        direct = _train_checkpoint(run, table, baseline)
        try:
            sampled = _train_checkpoint(
                run, table, with_gui, inspector=inspector,
            )
        finally:
            inspector.close()
    np.testing.assert_equal(direct, sampled)
    np.testing.assert_array_equal(
        [inv.args[0] for inv in plain.step.call_args_list],
        [inv.args[0] for inv in inspected.step.call_args_list],
    )
    if baseline.read_bytes() != with_gui.read_bytes():
        pytest.fail("Inspection changed the checkpoint contents.")
    observation = loads((tmp_path / "decision-0.json").read_text())
    expected_source = {
        "ppo": "learner", "dqn": "exploration", "dagger": "expert",
    }
    np.testing.assert_equal(observation["source"], expected_source[algorithm])
    updates = loads((tmp_path / "updates.json").read_text())["updates"]
    np.testing.assert_equal(updates[0]["model_revision"], 1)
    if not (updates[0]["losses"] and updates[0]["weight_max_by_group"]):
        pytest.fail("The optimizer sample did not include loss and weights.")


def test_stalled_inspection_does_not_stall_collection(tmp_path: Path) -> None:
    """Drop excess updates while the publishing thread cannot write."""
    inspector = _Inspector(tmp_path, "lane", "dqn")
    inspector.start(
        [{"port": 7501, "environment": 0}], (3, 8, 8), "discrete", "wheels",
    )
    stalled, release = Event(), Event()

    def wait_to_write(*_args: object) -> None:
        stalled.set()
        if not release.wait(5):
            pytest.fail("The test did not release the writer.")

    optimizer = torch.optim.Adam(nn.Linear(2, 2).parameters())
    try:
        with (
            patch.object(
                inspector, "_write", side_effect=wait_to_write,
            ) as write,
            patch(
                "duckietown_machine_learning.workloads._inspector._INTERVAL",
                0.0,
            ),
        ):
            inspector.optimized(optimizer, {"q": 1.0}, torch.tensor(1.0))
            if not stalled.wait(2):
                pytest.fail("The first update was not sent to the writer.")
            for _ in range(20):
                inspector.optimized(optimizer, {"q": 1.0}, torch.tensor(1.0))
            np.testing.assert_equal(write.call_count, 1)
            np.testing.assert_equal(
                inspector._queue.qsize(), 2,  # noqa: SLF001
            )
            inspector.close()
            release.set()
            inspector.close()
    finally:
        release.set()
        inspector.close()


def test_gym_lane_starts_are_specific_to_each_engine() -> None:
    """Check all maps before resetting each with its own poses."""
    first, second = Mock(num_envs=1), Mock(num_envs=1)
    starts = (
        ({"x": 0.88, "y": 0.185, "yaw": 0.0},),
        ({"x": 1.46, "y": 2.46, "yaw": 0.785},),
    )
    engines = (first, second)
    for engine, choices in zip(engines, starts, strict=True):
        engine.lane_start_choices.return_value = choices
        engine.reset.return_value = (_frames(10), {})
    with ThreadPoolExecutor(max_workers=2) as workers:
        environments = _EngineGroup(engines, workers, lane_starts=True)
        environments.reset(7, ())
        for engine, choices in zip(engines, starts, strict=True):
            engine.reset.assert_called_once_with(
                seed=7, options={"pose_choices": choices},
            )
            engine.reset.reset_mock()
        second.lane_start_choices.side_effect = ValueError(
            "No authored lane starts",
        )
        with pytest.raises(SystemExit, match="No authored lane starts"):
            environments.reset(7, ())
    for engine in engines:
        engine.reset.assert_not_called()


def test_forward_monitor_uses_body_heading_and_skips_reset_poses() -> None:
    """Reject reverse body motion, not reset teleports."""
    engine = Mock(num_envs=2)
    frames = _frames(10, 20)
    half = sqrt(0.5)
    initial = [
        [10, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, half, 0, 0, half],
    ]
    engine.reset.return_value = (frames, {"pose": np.array(initial)})
    steady = np.array([False, False])
    engine.step.side_effect = [
        (
            frames,
            np.zeros(2),
            steady,
            steady,
            {
                "reset_mask": np.array([True, False]),
                "pose": np.array(
                    [
                        [-5, 0, 0, 1, 0, 0, 0],
                        [0, 0.02, 0, half, 0, 0, half],
                    ],
                ),
            },
        ),
        (
            frames,
            np.zeros(2),
            steady,
            steady,
            {
                "reset_mask": steady,
                "pose": np.array(
                    [
                        [-4.9, 0, 0, 1, 0, 0, 0],
                        [0, 0.01, 0, half, 0, 0, half],
                    ],
                ),
            },
        ),
    ]
    with ThreadPoolExecutor(max_workers=1) as workers:
        group = _EngineGroup((engine,), workers, monitor_forward=True)
        group.reset(7, ())
        commands = np.zeros((2, 2), dtype=np.float32)
        group.step(commands)
        with pytest.raises(
            MotionSafetyError, match=r"Environment slot 1: .* -0\.01 m",
        ):
            group.step(commands)


def test_collect_keeps_terminal_frames_and_excludes_reset_rows() -> None:
    """Preserve final frames and flags without storing reset rows."""
    environments = Mock(replica_count=2)
    environments.reset.return_value = _frames(10, 20)
    frames = _frames(11, 21)
    rewards = np.array([1, 2], dtype=np.float32)
    terminated = np.array([True, False])
    truncated = np.array([False, False])
    reset_mask = np.array([False, False])
    first_step = _Step(frames, rewards, terminated, truncated, reset_mask)
    frames = _frames(12, 22)
    rewards = np.array([0, 3], dtype=np.float32)
    terminated = np.array([False, False])
    truncated = np.array([False, True])
    reset_mask = np.array([True, False])
    second_step = _Step(frames, rewards, terminated, truncated, reset_mask)
    environments.step.side_effect = [first_step, second_step]
    learner = Mock()
    learner.act.return_value = torch.zeros(2, 2)
    storage = LazyTensorStorage(3)
    buffer = ReplayBuffer(storage=storage, batch_size=4)
    replay = Mock(wraps=buffer)
    task = _matrix_learning._MatrixTask(environments, [], ())  # noqa: SLF001
    with patch.object(_learning, "ReplayBuffer", return_value=replay):
        counts = _learning._train(task, learner, 3, 7)  # noqa: SLF001
    if (counts.transitions, counts.updates) != (3, 2):
        pytest.fail("Expected three action transitions and two updates.")
    batch = TensorDict.cat(
        [write.args[0] for write in replay.extend.call_args_list],
    )
    pixels = batch["observations"][:, 0].mul(255)
    pixels = pixels.round()
    levels = pixels.tolist()
    next_pixels = batch["next_observations"][:, 0].mul(255)
    next_pixels = next_pixels.round()
    next_levels = next_pixels.tolist()
    reward_rows = batch["rewards"].tolist()
    terminated_rows = batch["terminated"].tolist()
    truncated_rows = batch["truncated"].tolist()
    transitions = zip(
        levels,
        next_levels,
        reward_rows,
        terminated_rows,
        truncated_rows,
        strict=True,
    )
    rows = list(transitions)
    if rows != [
        (10, 11, 1, True, False),
        (20, 21, 2, False, False),
        (21, 22, 3, False, True),
    ]:
        pytest.fail(f"Wrong replay transitions: {rows}")


def _one_step_engine(*levels: int) -> Mock:
    replica_count = len(levels)
    environment = Mock(replica_count=replica_count)
    environment.reset.return_value = _frames(*levels)
    inactive = np.zeros(replica_count, dtype=np.bool_)
    environment.lane_errors.return_value = (
        np.zeros((replica_count, 2), dtype=np.float32),
        ~inactive,
    )
    frames = _frames(*levels)
    rewards = np.ones(replica_count, dtype=np.float32)
    truncated = np.ones(replica_count, dtype=np.bool_)
    environment.step.return_value = _Step(
        frames,
        rewards,
        inactive,
        truncated,
        inactive,
    )
    return environment


def _invoke_workload(*arguments: str) -> None:
    with patch.object(
        sys,
        "argv",
        ["workloads", *arguments, "--device", "cpu"],
    ):
        main()


@pytest.mark.parametrize("job", ["train", "execute"])
def test_gym_lane_start_flags_build_pose_only_profile(
    tmp_path: Path, job: str,
) -> None:
    """Accept authored starts without changing sensor settings."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    record = tmp_path / "lane-starts.jsonl"
    with patch.object(_matrix_learning, job) as workload:
        _invoke_workload(
            job, "a2c", "--run", "lane", "--seed", "42",
            "--port", "7501", "--port", "7511",
            "--lane-starts", "--domain-randomization-record", str(record),
        )

    workload.assert_called_once()
    run = workload.call_args.args[0]
    if not run.lane_starts:
        pytest.fail("The workload did not enable authored lane starts.")
    np.testing.assert_equal(run.ports, [7501, 7511])
    np.testing.assert_equal(run.episode_record, record)
    seed = episode.EpisodeSeed(42, "engine_0/environment_0", 0)
    settings = run.episode_profile(seed)
    np.testing.assert_equal(settings, episode.EpisodeSettings())


def test_gym_domain_draws_ignore_ports_and_reset_order() -> None:
    """Keep independent draws for each logical episode and family."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    from duckietown_machine_learning.workloads._domain_randomization import (  # noqa: PLC0415
        _EpisodeProfile,
    )

    az_min, az_max = 0.0, 360.0
    el_min, el_max = 15.0, 75.0
    profile = _EpisodeProfile(
        (-1.0, 1.0), (0, 3),
        sun_azimuth_deg=(az_min, az_max), sun_elevation_deg=(el_min, el_max),
    )
    exposure_only = _EpisodeProfile(exposure_ev=(-1.0, 1.0))
    delay_only = _EpisodeProfile(observation_delay=(0, 3))
    sun_only = _EpisodeProfile(
        sun_azimuth_deg=(az_min, az_max), sun_elevation_deg=(el_min, el_max),
    )
    outcomes = []
    episode_count = 4
    with patch(
        "gym_duckiematrix.db21j_vector_env.DuckiematrixDB21JVectorEnv",
    ) as create:
        for ports, episodes in (
            ([7501, 8501], range(episode_count)),
            ([9501, 7501], range(episode_count - 1, -1, -1)),
        ):
            create.reset_mock()
            with _connect_engines(ports, 128, episode_profile=profile):
                samples = {}
                for invocation in create.call_args_list:
                    namespace = invocation.kwargs["replica_namespace"]
                    sample = invocation.kwargs["episode_sampler"]
                    for index in episodes:
                        key = episode.EpisodeSeed(
                            42, f"{namespace}/environment_0", index,
                        )
                        settings = sample(key)
                        np.testing.assert_equal(
                            settings.camera_exposure,
                            exposure_only(key).camera_exposure,
                        )
                        np.testing.assert_equal(
                            settings.observation_delay_steps,
                            delay_only(key).observation_delay_steps,
                        )
                        np.testing.assert_equal(
                            settings.sun_direction,
                            sun_only(key).sun_direction,
                        )
                        sun = settings.sun_direction
                        if not (
                            -1 <= settings.camera_exposure.offset_ev <= 1
                            and settings.observation_delay_steps in range(4)
                            and az_min <= sun.azimuth_deg <= az_max
                            and el_min <= sun.elevation_deg <= el_max
                        ):
                            pytest.fail("A sample was outside its bounds.")
                        samples[key] = settings
                outcomes.append(samples)
    np.testing.assert_equal(outcomes[0], outcomes[1])
    np.testing.assert_equal(len(outcomes[0]), 2 * episode_count)
    offsets = {
        value.camera_exposure.offset_ev for value in outcomes[0].values()
    }
    if len(offsets) <= 1:
        pytest.fail("Different episodes received the same exposure draw.")


def test_gym_sun_ranges_reach_the_profile_and_must_be_paired(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Build a sun-only sampler instead of nominal settings."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    args = (
        "execute", "a2c", "--run", "lane", "--sun-azimuth-deg-range", "0", "0",
        "--domain-randomization-record", str(tmp_path / "sun.jsonl"),
    )
    with pytest.raises(SystemExit) as failure:
        _invoke_workload(*args)
    np.testing.assert_equal(failure.value.code, 2)
    if "Specify both sun angle ranges" not in capsys.readouterr().err:
        pytest.fail(
            "A partial sun angle request must explain which range is missing.",
        )
    with patch.object(_matrix_learning, "execute") as workload:
        _invoke_workload(*args, "--sun-elevation-deg-range", "30", "30")
    run = workload.call_args.args[0]
    settings = run.episode_profile(
        episode.EpisodeSeed(42, "engine_0/environment_0", 0),
    )
    np.testing.assert_equal(settings.model_dump(exclude_none=True), {
        "sun_direction": {"azimuth_deg": 0.0, "elevation_deg": 30.0},
    })


def test_frame_delivery_cli_records_distinct_replay_seeds(
    tmp_path: Path,
) -> None:
    """Use episode identity rather than sampling order or delay."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    with patch.object(_matrix_learning, "execute") as workload:
        _invoke_workload(
            "execute", "a2c", "--run", "lane",
            "--frame-delivery", "3", "2", "0.5", "2",
            "--domain-randomization-record", str(tmp_path / "timing.jsonl"),
        )
    profile = workload.call_args.args[0].episode_profile
    identity = episode.EpisodeSeed(42, "engine_0/environment_1", 0)
    next_episode = episode.EpisodeSeed(42, "engine_0/environment_1", 1)
    first, second = (
        profile(identity).frame_delivery,
        profile(next_episode).frame_delivery,
    )
    np.testing.assert_equal(profile(identity).frame_delivery, first)
    np.testing.assert_equal(first.model_dump(exclude={"seed"}), {
        "period_steps": 3, "jitter_steps": 2, "drop_probability": 0.5,
        "max_consecutive_drops": 2,
    })
    if first.seed == second.seed:
        pytest.fail("The frame delivery seed should be separate per episode.")


def test_vehicle_dynamics_cli_draws_only_complete_motor_profiles(
    tmp_path: Path,
) -> None:
    """Draw fitted motor coefficients and delay together."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    fitted = tmp_path / "supply-low.json"
    fitted.write_text(
        '{"motor_constant_left":30,"motor_constant_right":27,"trim":0.1,'
        '"command_delay_s":0.02,"pwm_deadband_left":0.12,"pwm_deadband_right":0.08}',
        encoding="utf-8",
    )
    with patch.object(_matrix_learning, "execute") as workload:
        _invoke_workload(
            "execute", "a2c", "--run", "lane",
            "--vehicle-dynamics", "25", "31", "-0.1", "0.03",
            "--vehicle-dynamics-profile", str(fitted),
            "--domain-randomization-record", str(tmp_path / "motor.jsonl"),
        )
    profile = workload.call_args.args[0].episode_profile
    seeds = [
        episode.EpisodeSeed(42, "engine_0/environment_0", i) for i in range(8)
    ]
    draws = [
        tuple(profile(seed).vehicle_dynamics.model_dump().values())
        for seed in seeds
    ]
    np.testing.assert_equal(sorted(set(draws)), [
        (25.0, 31.0, -0.1, 0.03, 0.0, 0.0),
        (30.0, 27.0, 0.1, 0.02, 0.12, 0.08),
    ])
    np.testing.assert_equal(
        [
            tuple(profile(seed).vehicle_dynamics.model_dump().values())
            for seed in seeds[::-1]
        ],
        draws[::-1],
    )


def test_camera_effects_cli_loads_correlated_replay_profiles(
    tmp_path: Path,
) -> None:
    """Vary episode noise without mixing image coefficients."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    camera = tmp_path / "camera.json"
    camera.write_text(
        '{"white_balance_rgb":[1.1,1.0,0.9],"noise_std_8bit":3.0}',
        encoding="utf-8",
    )
    with patch.object(_matrix_learning, "execute") as workload:
        _invoke_workload(
            "execute", "a2c", "--run", "lane", "--camera-effects", str(camera),
            "--domain-randomization-record", str(tmp_path / "effects.jsonl"),
        )
    profile = workload.call_args.args[0].episode_profile
    identity = episode.EpisodeSeed(42, "engine_0/environment_0", 0)
    first = profile(identity).camera_effects
    later = profile(episode.EpisodeSeed(42, "engine_0/environment_0", 1))
    np.testing.assert_equal(first, profile(identity).camera_effects)
    np.testing.assert_equal(first.white_balance_rgb, (1.1, 1.0, 0.9))
    np.testing.assert_equal(first.noise_std_8bit, 3.0)
    if first.seed == later.camera_effects.seed:
        pytest.fail("The policy-image noise should use an episode-local seed.")


def test_route_evaluation_requires_ordered_lap_and_recognizes_timeout() -> (
    None
):
    """Reject stalled laps and jumps to the finish."""
    from duckietown_machine_learning.workloads.route_evaluation import (  # noqa: PLC0415
        _Lap,
    )

    cells = ((1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0))
    lane = Mock()
    lane.get_grid_coords.side_effect = lambda p: (int(p[0]), int(p[2]))
    lane.closest_curve_point.side_effect = lambda p, _: (
        p,
        np.array([1.0, 0.0, 0.0]),
    )
    start = np.array([1.5, 0, 0.5])
    first = _Lap.begin("start", cells, {"yaw": 0.0}, lane, start)
    first.observe(start, off_road=False, timed_out=True)
    np.testing.assert_equal(first.report()["outcome"], "timeout")

    wrong_way = _Lap.begin("start", cells, {"yaw": 0.0}, lane, start)
    wrong_way.observe(np.array([0.5, 0, 0.5]), off_road=False, timed_out=False)
    np.testing.assert_equal(wrong_way.report()["outcome"], "left_route")

    lap = _Lap.begin("start", cells, {"yaw": 0.0}, lane, start)
    for x, y in cells[1:]:
        lap.observe(
            np.array([x + 0.5, 0, y + 0.5]), off_road=False, timed_out=False,
        )
    lap.observe(np.array([1.1, 0, 0.5]), off_road=False, timed_out=False)
    np.testing.assert_equal(lap.report()["outcome"], None)
    lap.observe(start, off_road=False, timed_out=False)
    np.testing.assert_equal(lap.report()["outcome"], "completed")


def test_route_evaluation_replays_one_profile_and_reports_both_laps(
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    """Pass fixed settings and the verified map ID to both Gym slots."""
    episode = pytest.importorskip("gym_duckiematrix.episode")
    from duckietown_machine_learning.workloads import (  # noqa: PLC0415
        route_evaluation,
    )

    (tmp_path / "scenario_manifest.json").write_text(
        dumps(
            {
                "format_version": 1,
                "generator": "straight-curve-v1",
                "route_shape_sha256": "b" * 64,
                "route": [
                    [1, 0],
                    [2, 0],
                    [2, 1],
                    [2, 2],
                    [1, 2],
                    [0, 2],
                    [0, 1],
                    [0, 0],
                ],
                "starts": {
                    "forward": {"x": 1.5, "y": 0.3, "yaw": 0},
                    "reverse": {"x": 1.5, "y": 0.7, "yaw": np.pi},
                },
            },
        ),
        encoding="utf-8",
    )
    settings_path = tmp_path / "settings.json"
    settings = episode.EpisodeSettings(observation_delay_steps=2)
    settings_path.write_text(settings.model_dump_json(), encoding="utf-8")
    lane = Mock(road_tile_size=1)
    lane.get_grid_coords.return_value = (1, 0)
    lane.closest_curve_point.side_effect = lambda p, _: (
        p,
        np.array([1.0, 0.0, 0.0]),
    )
    route = route_evaluation._Route.load(tmp_path)  # noqa: SLF001
    engine = Mock(
        num_envs=2, _lanes=(lane, lane), scenario_identity=route.identity,
    )
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    positions = np.array([[1.5, 0.3, 0.0], [1.5, 0.7, 0.0]])
    info = {"pose": positions, "reset_mask": [False, False]}
    engine.reset.return_value = frames, info
    engine.step.return_value = (
        frames,
        [0, 0],
        [False, False],
        [True, True],
        info,
    )
    with (
        patch.object(
            route_evaluation,
            "_connect_engines",
            return_value=nullcontext((engine,)),
        ),
        patch.object(
            route_evaluation, "_expert", return_value=np.zeros((2, 2)),
        ),
    ):
        route_evaluation.main([
            "--expert", "--route", "7501", str(tmp_path), "--steps", "1",
            "--episode-settings", str(settings_path),
        ])

    options = engine.reset.call_args.kwargs["options"]
    np.testing.assert_equal(options["episode_settings"], [settings, settings])
    np.testing.assert_equal(
        options["scenario_manifest_sha256"], route.identity["manifest_sha256"],
    )
    result = loads(capsys.readouterr().out)
    np.testing.assert_equal(result["observation_delay_steps"], 2)
    np.testing.assert_equal(result["episode_settings"], settings.model_dump())
    np.testing.assert_equal(
        [lap["outcome"] for lap in result["routes"][0]["laps"]],
        ["timeout", "timeout"],
    )


def test_gym_domain_record_writes_resets_as_jsonl(tmp_path: Path) -> None:
    """Record each reset without overwriting an existing file."""
    pytest.importorskip("gym_duckiematrix.episode")
    from duckietown_machine_learning.workloads._domain_randomization import (  # noqa: PLC0415
        _EpisodeProfile,
    )

    record = tmp_path / "episodes.jsonl"
    initial = [
        {"replica_id": "first", "episode_index": 0},
        {"replica_id": "second", "episode_index": 0},
    ]
    following = {"replica_id": "first", "episode_index": 1}
    engine = Mock(num_envs=2)
    images = _frames(1, 2)
    engine.reset.return_value = (images, {"domain_randomization": initial})
    flags = np.zeros(2, dtype=bool)
    current = (images, np.zeros(2), flags, flags)
    engine.step.side_effect = [
        (*current, {"reset_mask": np.array([False, False])}),
        (*current, {
            "reset_mask": np.array([True, False]),
            "domain_randomization": [following, None],
        }),
    ]
    profile = _EpisodeProfile(observation_delay=(0, 2))
    with (
        patch(
            "duckietown_machine_learning.workloads._duckiematrix._connect_engines",
            return_value=nullcontext([engine]),
        ),
        _environments(
            [7501], 128, episode_profile=profile, episode_record=record,
        ) as environments,
    ):
        environments.reset(42, ())
        actions = np.zeros((2, 2), dtype=np.float32)
        environments.step(actions)
        environments.step(actions)
        np.testing.assert_equal(
            [loads(line) for line in record.read_text().splitlines()],
            [
                {"environment_id": "first", "episode_index": 0},
                {"environment_id": "second", "episode_index": 0},
                {"environment_id": "first", "episode_index": 1},
            ],
        )
    with (
        pytest.raises(SystemExit, match="Cannot create episode record"),
        _environments(
            [7501], 128, episode_profile=profile, episode_record=record,
        ),
    ):
        pytest.fail("A new run must not overwrite an existing record.")


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (
            ["--observation-delay-steps", "0"],
            "conflicts with --observation-delay-steps",
        ),
        (
            ["--realtime", "map_0/vehicle_0"],
            "Domain randomization requires Gym mode",
        ),
    ],
)
def test_gym_domain_profile_rejects_conflicting_options(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    message: str,
) -> None:
    """Reject Realtime sampling and explicit fixed zero before setup."""
    with pytest.raises(SystemExit) as failure:
        _invoke_workload(
            "execute", "a2c", "--run", "lane",
            "--observation-delay-range", "0", "2",
            "--domain-randomization-record", str(tmp_path / "episodes.jsonl"),
            *flags,
        )
    np.testing.assert_equal(failure.value.code, 2)
    if message not in capsys.readouterr().err:
        pytest.fail(f"Expected argument error: {message}.")


def test_one_environment_training_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Use singular nouns for one and plural nouns for zero."""
    path = tmp_path / "lane.pt"
    run = _SimulationRun("bc", "cpu", "lane", (7501,), 1, 7, [])
    with (
        patch.object(
            _matrix_learning,
            "_environments",
            return_value=nullcontext(_one_step_engine(20)),
        ),
        patch.object(
            _matrix_learning, "_train", return_value=_TrainingCounts(1, 1, 1),
        ),
    ):
        _train_checkpoint(run, (), path)
    np.testing.assert_equal(
        capsys.readouterr().out.splitlines(),
        [
            "Training BC on 1 environment (1 Engine) on cpu.",
            f"Saved {path} after 1 transition and 1 update.",
            "Collected 1 expert label (1 expert action, 0 learner actions).",
        ],
    )


@pytest.mark.parametrize("algorithm", tuple(_ALGORITHMS))
@pytest.mark.parametrize("forward_only", [False, True])
def test_matrix_train_execute_share_checkpoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    algorithm: str,
    *,
    forward_only: bool,
) -> None:
    """Run the policy with one environment after training with two."""
    training = _one_step_engine(10, 20)
    execution = _one_step_engine(30)
    path = tmp_path / ".duckietown" / "ml" / "runs" / "lane.pt"
    training_context = nullcontext(training)
    execution_context = nullcontext(execution)
    capabilities = _ALGORITHMS[algorithm]
    options = []
    calibration = ["--wheel-calibration", "0.1", "0.3", "0.5"]
    if forward_only:
        options.extend(["--forward-only", "0.15", "1", *calibration])
    elif capabilities.discrete_only:
        options.extend(
            ["--wheel-action", "0.5", "0.5", "--wheel-action", "0.25", "0.75"],
        )
    if capabilities.needs_expert:
        options.extend(["--expert", "lane"])
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            _matrix_learning,
            "_environments",
            side_effect=[training_context, execution_context],
        ) as connect,
    ):
        _invoke_workload(
            "train",
            algorithm,
            "--run",
            "lane",
            "--steps",
            "2",
            *options,
        )
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        expected_format = (
            "duckietown-forward-lane-v1"
            if forward_only
            else "duckiematrix-learner-v1"
        )
        if (checkpoint["format"], checkpoint["algorithm"]) != (
            expected_format,
            algorithm,
        ):
            pytest.fail(f"{algorithm} did not save a shared lane checkpoint.")
        _invoke_workload(
            "execute",
            algorithm,
            "--run",
            "lane",
            "--steps",
            "1",
            "--port",
            "8501",
            "--observation-delay-steps",
            "4",
            *(calibration if forward_only else ()),
        )
    output = capsys.readouterr().out
    expected = (
        f"Training {algorithm.upper()} on 2 environments (1 Engine) on cpu.",
        (
            f"Executed {path} on cpu: "
            "1 environment, 1 transition, mean return 1.00 "
            "(0 environments terminated)."
        ),
    )
    if not all(line in output for line in expected):
        pytest.fail(f"Unexpected Gym workload summary:\n{output}")
    training_call = call(
        [7501], 128, monitor_forward=forward_only, lane_starts=False,
        observation_delay_steps=None,
        episode_profile=None, episode_record=None,
    )
    execution_call = call(
        [8501], 1, monitor_forward=forward_only, lane_starts=False,
        observation_delay_steps=4,
        episode_profile=None, episode_record=None,
    )
    connect.assert_has_calls([training_call, execution_call])
    execution.step.assert_called_once()
    commands = execution.step.call_args.args[0]
    np.testing.assert_equal(commands.shape, (1, 2))
    if forward_only:
        for invocation in [
            *training.step.call_args_list,
            execution.step.call_args,
        ]:
            driven = invocation.args[0] * np.array([0.3, 0.5])
            forward = driven.mean(axis=1)
            yaw = (driven[:, 1] - driven[:, 0]) / 0.1
            forward_atol = 1e-8
            if (
                np.any(forward < -forward_atol)
                or np.any(forward > 0.15 + forward_atol)
                or np.any(
                    abs(yaw) > 1 + 1e-7,
                )
            ):
                pytest.fail(f"Command exceeds saved body limits: {driven}")
        send = Mock()
        robot = PhysicalLaneFollower(
            path,
            calibration=WheelCalibration(0.12, 0.4, 0.4),
            send_wheels=send,
            max_sample_age_s=0.2,
            reverse_tolerance_m=0.001,
        )
        with patch(
            "duckietown_machine_learning.lane_following.monotonic",
            return_value=10,
        ):
            robot.step(
                _frames(30)[0],
                PlanarPose(0, 0, 0),
                frame_time_s=9.9,
                pose_time_s=9.9,
            )
        robot_wheels = np.array(send.call_args.args) * 0.4
        simulator_wheels = commands[0] * [0.3, 0.5]
        np.testing.assert_allclose(
            robot_wheels.mean(),
            simulator_wheels.mean(),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            (robot_wheels[1] - robot_wheels[0]) / 0.12,
            (simulator_wheels[1] - simulator_wheels[0]) / 0.1,
            atol=1e-7,
        )
    elif capabilities.discrete_only and tuple(commands[0]) not in {
        (0.5, 0.5),
        (0.25, 0.75),
    }:
        pytest.fail(f"Expected an action from the saved table, got {commands}")


@pytest.mark.parametrize(
    ("pose", "frame_time", "pose_time", "error"),
    [
        (PlanarPose(0.99, 0, 0), 9.95, 9.95, "Unsafe signed forward"),
        (PlanarPose(1, 0, 0), 9.95, 9.9, "must both advance"),
        (PlanarPose(1, 0, 0), 9.5, 9.95, "timestamp is stale"),
    ],
)
def test_physical_lane_follower_stops_and_latches_on_bad_feedback(
    tmp_path: Path,
    pose: PlanarPose,
    frame_time: float,
    pose_time: float,
    error: str,
) -> None:
    """Stop permanently on measured reversal or stale sensor data."""
    send = Mock()
    with (
        patch.object(
            _matrix_learning,
            "_load_forward_policy",
            return_value=(
                ForwardOnlyLimits(0.1, 1),
                Mock(return_value=(0.0, 0.0)),
            ),
        ),
        patch(
            "duckietown_machine_learning.lane_following.monotonic",
            return_value=10,
        ),
    ):
        follower = PhysicalLaneFollower(
            tmp_path / "lane.pt",
            calibration=WheelCalibration(0.1, 0.3, 0.4),
            send_wheels=send,
            max_sample_age_s=0.2,
            reverse_tolerance_m=0.001,
        )
        frame = _frames(30)[0]
        follower.step(
            frame,
            PlanarPose(1, 0, 0),
            frame_time_s=9.9,
            pose_time_s=9.9,
        )
        with pytest.raises(MotionSafetyError, match=error):
            follower.step(
                frame,
                pose,
                frame_time_s=frame_time,
                pose_time_s=pose_time,
            )
        with pytest.raises(
            MotionSafetyError,
            match="Lane follower is stopped",
        ):
            follower.step(
                frame,
                PlanarPose(1, 0, 0),
                frame_time_s=9.98,
                pose_time_s=9.98,
            )
    expected_commands = 2
    if send.call_count != expected_commands:
        pytest.fail(f"Expected one drive and one stop: {send.call_args_list}")
    send.assert_called_with(0.0, 0.0)


def test_physical_lane_follower_surfaces_failed_stop(tmp_path: Path) -> None:
    """Preserve the reversal fault when the stop command also fails."""
    transport_error = OSError("Wheel driver disconnected.")
    send = Mock(side_effect=[None, transport_error])
    with (
        patch.object(
            _matrix_learning,
            "_load_forward_policy",
            return_value=(
                ForwardOnlyLimits(0.1, 1),
                Mock(return_value=(0.0, 0.0)),
            ),
        ),
        patch(
            "duckietown_machine_learning.lane_following.monotonic",
            return_value=10,
        ),
    ):
        follower = PhysicalLaneFollower(
            tmp_path / "lane.pt",
            calibration=WheelCalibration(0.1, 0.3, 0.4),
            send_wheels=send,
            max_sample_age_s=0.2,
            reverse_tolerance_m=0.001,
        )
        frame = _frames(30)[0]
        follower.step(
            frame,
            PlanarPose(1, 0, 0),
            frame_time_s=9.9,
            pose_time_s=9.9,
        )
        with pytest.raises(
            ExceptionGroup,
            match="zero-command stop",
        ) as faults:
            follower.step(
                frame,
                PlanarPose(0.99, 0, 0),
                frame_time_s=9.95,
                pose_time_s=9.95,
            )
        reversal, failed_stop = faults.value.exceptions
        if (
            not isinstance(reversal, MotionSafetyError)
            or "Unsafe signed forward displacement" not in str(reversal)
            or failed_stop is not transport_error
        ):
            pytest.fail(f"Expected reversal and stop faults: {faults.value}")
        with pytest.raises(
            MotionSafetyError,
            match="Lane follower is stopped",
        ):
            follower.step(
                frame,
                PlanarPose(1, 0, 0),
                frame_time_s=9.98,
                pose_time_s=9.98,
            )
    send.assert_called_with(0.0, 0.0)


def test_forward_training_rejects_a_profile_that_would_saturate(
    tmp_path: Path,
) -> None:
    """Reject an infeasible drive before touching the simulator."""
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(_matrix_learning, "_environments") as connect,
        pytest.raises(SystemExit, match="exceed the calibrated wheel speeds"),
    ):
        _invoke_workload(
            "train",
            "ppo",
            "--run",
            "lane",
            "--forward-only",
            "0.2",
            "4",
            "--wheel-calibration",
            "0.1",
            "0.3",
            "0.5",
        )
    connect.assert_not_called()


def test_realtime_records_portable_policy_requests(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Store observations and portable policy requests from Realtime."""
    path = tmp_path / "lane.zip"
    frame = np.array([[[20, 30, 40]]], dtype=np.uint8)
    sample = SimpleNamespace(
        frame=frame,
        pose=SimpleNamespace(
            position=SimpleNamespace(x=1, y=2, z=0),
            rotation=SimpleNamespace(w=1, x=0, y=0, z=0),
        ),
        frame_time_s=9.9,
        pose_time_s=9.95,
    )
    stream = Mock()
    read = Mock(return_value=sample)
    stream.feedback.return_value = nullcontext(read)
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            _matrix_learning,
            "_environments",
            return_value=nullcontext(_one_step_engine(20)),
        ) as gym,
        patch.object(_realtime, "_topics", return_value=stream) as connect,
        patch(
            "duckietown_machine_learning.lane_following.monotonic",
            return_value=10,
        ),
    ):
        _invoke_workload(
            "train",
            "a2c",
            "--run",
            "lane",
            "--steps",
            "2",
            "--forward-only",
            "0.15",
            "1",
            "--wheel-calibration",
            "0.1",
            "0.3",
            "0.5",
        )
        _invoke_workload(
            "execute",
            "a2c",
            "--run",
            "lane",
            "--steps",
            "1",
            "--realtime",
            "map_0/vehicle_0",
            "--record",
            str(path),
            "--wheel-calibration",
            "0.14",
            "0.4",
            "0.6",
        )
    output = capsys.readouterr().out
    if "in Realtime on map_0/vehicle_0: 1 decision.\n" not in output:
        pytest.fail(f"Unexpected Realtime execution summary:\n{output}")
    gym.assert_called_once()
    connect.assert_called_once_with("map_0/vehicle_0", 7501)
    stream.feedback.assert_called_once()
    read.assert_called_once()
    stream.send_wheels.assert_called_with(0.0, 0.0)
    with ZipFile(path) as archive:
        manifest = loads(archive.read("manifest.json"))
        row = loads(archive.read("samples/000000.json"))
        with archive.open("samples/000000.npy") as raw:
            np.testing.assert_array_equal(
                np.lib.format.read_array(raw, allow_pickle=False),
                frame,
            )
    if (
        manifest["samples"] != 1
        or manifest["action_source"] != "policy_request"
    ):
        pytest.fail(f"Invalid recording manifest: {manifest}")
    np.testing.assert_equal(
        (row["frame_time_s"], row["pose_time_s"], row["command_time_s"]),
        (9.9, 9.95, 10),
    )
    throttle, turn = row["normalized_action"]
    target_forward, target_yaw = ForwardOnlyLimits(0.15, 1).decode(
        throttle,
        turn,
    )
    left, right = np.array(row["wheel_commands"]) * [0.4, 0.6]
    np.testing.assert_allclose(
        ((left + right) / 2, (right - left) / 0.14),
        (target_forward, target_yaw),
    )
    np.testing.assert_equal(
        stream.send_wheels.call_args_list[0].args,
        tuple(row["wheel_commands"]),
    )


def test_physical_runner_stops_on_timeout_without_partial_recording(
    tmp_path: Path,
) -> None:
    """Do not publish a complete-looking archive after feedback loss."""
    path = tmp_path / "lane.zip"
    sample = LaneSample(_frames(30)[0], PlanarPose(1, 0, 0), 9.9, 9.9)
    read = Mock(side_effect=[sample, TimeoutError("No new pose.")])
    send = Mock()
    with (
        patch.object(
            _matrix_learning,
            "_load_forward_policy",
            return_value=(
                ForwardOnlyLimits(0.1, 1),
                Mock(return_value=(0.0, 0.0)),
            ),
        ),
        patch(
            "duckietown_machine_learning.lane_following.monotonic",
            return_value=10,
        ),
    ):
        follower = PhysicalLaneFollower(
            tmp_path / "lane.pt",
            calibration=WheelCalibration(0.1, 0.3, 0.4),
            send_wheels=send,
            max_sample_age_s=0.2,
            reverse_tolerance_m=0.001,
        )
        with pytest.raises(TimeoutError, match="No new pose"):
            follower.run(read, steps=2, record=path)
    read.assert_has_calls([call(0.2), call(0.2)])
    send.assert_called_with(0.0, 0.0)
    if path.exists():
        pytest.fail("A failed run published an archive.")


def test_execute_reports_invalid_saved_wheel_actions(tmp_path: Path) -> None:
    """Reject malformed action tables before connecting to an Engine."""
    algorithm = next(
        name
        for name, capabilities in _ALGORITHMS.items()
        if capabilities.discrete_only
    )
    directory = tmp_path / ".duckietown" / "ml" / "runs"
    directory.mkdir(parents=True)
    checkpoint = directory / "lane.pt"
    torch.save(
        {
            "format": _matrix_learning._FORMAT,  # noqa: SLF001
            "task": _matrix_learning._TASK,  # noqa: SLF001
            "algorithm": algorithm,
            "wheel_actions": ((0.5, 0.5), (2**1024, 0)),
            "learner": {},
        },
        checkpoint,
    )
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(_matrix_learning, "_environments") as connect,
        pytest.raises(SystemExit, match=r"Invalid wheel actions.*lane\.pt"),
    ):
        _invoke_workload("execute", algorithm, "--run", "lane")
    connect.assert_not_called()


def _legacy_network(input_size: int, output_size: int) -> nn.Sequential:
    input_layer = nn.Linear(input_size, 64)
    input_activation = nn.ReLU()
    hidden_layer = nn.Linear(64, 64)
    hidden_activation = nn.ReLU()
    output_layer = nn.Linear(64, output_size)
    return nn.Sequential(
        input_layer,
        input_activation,
        hidden_layer,
        hidden_activation,
        output_layer,
    )


def test_execute_preserves_legacy_ddpg_actions(tmp_path: Path) -> None:
    """Load prior ReLU weights without changing their wheel commands."""
    actor = _legacy_network(192, 2)
    with torch.no_grad():
        for layer in actor:
            if isinstance(layer, nn.Linear):
                layer.weight.fill_(1 / layer.in_features)
                layer.bias.fill_(0.25)
    critic_network = _legacy_network(194, 1)
    critic = _learning._Critic(critic_network)  # noqa: SLF001
    learner = DDPG(actor, critic, 2)
    directory = tmp_path / ".duckietown" / "ml" / "runs"
    directory.mkdir(parents=True)
    state = learner.state_dict()
    torch.save(
        {"format": "duckiematrix-ddpg-v1", "learner": state},
        directory / "lane.pt",
    )
    execution = _one_step_engine(128)
    execution_context = nullcontext(execution)
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            _matrix_learning,
            "_environments",
            return_value=execution_context,
        ) as connect,
    ):
        with pytest.raises(SystemExit, match="does not match recipe"):
            _invoke_workload("execute", "td3", "--run", "lane")
        connect.assert_not_called()
        _invoke_workload("execute", "ddpg", "--run", "lane", "--steps", "1")
    observations = torch.full((1, 192), 128 / 255)
    expected_actions = learner.act(observations)
    expected = expected_actions.numpy()
    np.testing.assert_allclose(execution.step.call_args.args[0], expected)
