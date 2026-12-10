# Copyright (c) 2026 Duckietown contributors

"""Build the distributions and smoke-test the installed wheel."""

import sys
import venv
from pathlib import Path

import pytest

from duckietown_machine_learning.workloads import _ALGORITHMS

pytest_plugins = ("pytester",)

_TEST_FILE = Path(__file__)
PROJECT_ROOT = _TEST_FILE.resolve().parents[2]
WORKLOADS = "duckietown_machine_learning.workloads"
ARGUMENT_ERROR = 2

CHECK_IMPORT = """
from importlib.metadata import version
from importlib.util import find_spec

import duckietown_machine_learning

installed_version = version("duckietown-machine-learning")
assert duckietown_machine_learning.__version__ == installed_version
assert find_spec("duckietown_machine_learning_tests") is None
for group, modules in (
    ("reinforcement_learning", ("a2c", "ddpg", "dqn", "ppo", "sac", "td3")),
    ("imitation_learning", ("behavioral_cloning", "dagger")),
):
    for module in modules:
        assert find_spec(f"duckietown_machine_learning.{group}.{module}")
print(
    f"Imported duckietown-machine-learning {installed_version} from "
    f"{duckietown_machine_learning.__file__}"
)
"""


def _run_command(pytester: pytest.Pytester, *arguments: str | Path) -> None:
    result = pytester.run(*arguments)
    if result.ret != 0:
        pytest.fail(f"Command exited with status {result.ret}")


def test_wheel_installs_and_imports(pytester: pytest.Pytester) -> None:
    """Build and import the wheel outside the source checkout."""
    distribution_directory = pytester.path / "dist"
    _run_command(
        pytester,
        sys.executable,
        "-m",
        "build",
        "--outdir",
        distribution_directory,
        PROJECT_ROOT,
    )
    (wheel,) = distribution_directory.glob("*.whl")

    environment_directory = pytester.path / "venv"
    venv.create(environment_directory, with_pip=True)
    executable = (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    python = environment_directory / executable
    _run_command(
        pytester,
        python,
        "-I",
        "-m",
        "pip",
        "install",
        "--no-index",
        wheel,
    )
    _run_command(pytester, python, "-I", "-c", CHECK_IMPORT)

    for job in ("test", "benchmark"):
        result = pytester.run(
            python,
            "-I",
            "-m",
            WORKLOADS,
            job,
            "unknown_learner",
            "--device",
            "cpu",
        )
        if result.ret != ARGUMENT_ERROR:
            pytest.fail(f"{job} accepted an unimplemented algorithm")
        expected = f"*Unsupported algorithm 'unknown_learner' for {job}.*"
        result.stderr.fnmatch_lines([expected])

    for algorithm, capabilities in _ALGORITHMS.items():
        if capabilities.discrete_only:
            expected = "*requires at least two explicit --wheel-action pairs."
        elif capabilities.needs_expert:
            expected = "*training requires --expert lane."
        else:
            continue
        result = pytester.run(
            python,
            "-I",
            "-m",
            WORKLOADS,
            "train",
            algorithm,
            "--device",
            "cpu",
            "--run",
            "missing-options",
        )
        if result.ret != ARGUMENT_ERROR:
            pytest.fail(
                f"Training {algorithm} accepted missing recipe options.",
            )
        result.stderr.fnmatch_lines([expected])

    result = pytester.run(
        python,
        "-I",
        "-m",
        WORKLOADS,
        "train",
        next(iter(_ALGORITHMS)),
        "--device",
        "cpu",
        "--run",
        "duplicate",
        "--port",
        "7501",
        "--port",
        "7501",
    )
    if result.ret != ARGUMENT_ERROR:
        pytest.fail("Training accepted the same Engine port twice.")
    result.stderr.fnmatch_lines(["*Select each Engine port only once."])


@pytest.mark.parametrize("algorithm", tuple(_ALGORITHMS))
def test_cli_validates_checkpoint(
    pytester: pytest.Pytester,
    algorithm: str,
) -> None:
    """Run CPU validation with the installed training extra."""
    result = pytester.run(
        sys.executable,
        "-I",
        "-m",
        WORKLOADS,
        "test",
        algorithm,
        "--device",
        "cpu",
    )
    if result.ret != 0:
        pytest.fail(f"{algorithm} validation exited with status {result.ret}")
    result.stdout.fnmatch_lines(
        [
            f"PASS: {algorithm.upper()} updated on cpu, "
            f"{space} actions and checkpoint verified."
            for space in _ALGORITHMS[algorithm].action_spaces
        ],
    )
