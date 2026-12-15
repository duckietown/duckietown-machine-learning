# ruff: noqa: INP001
"""Verify that release checks require current software evidence."""

import pytest
from runtime_compatibility import problems

from duckietown_machine_learning.workloads import _ALGORITHMS

type Matrix = dict[str, dict[str, dict[str, str]]]


@pytest.fixture
def matrix() -> Matrix:
    """Include a perception workload that never commands wheels."""
    return {
        name: {
            target: {
                "status": "verified",
                "evidence": "https://example.test/run-evidence",
                "release": "v1.2.3",
            }
            for target in ("duckiematrix", "viewer")
        }
        for name in {*_ALGORITHMS, "tabular-q-learning", "lane-segmentation"}
    }


def test_inventory_does_not_drop_unverified_workloads(matrix: Matrix) -> None:
    """Keep distinct learners and all required targets in the matrix."""
    del matrix["tabular-q-learning"]
    del matrix["a2c"]["viewer"]
    issues = problems(matrix)
    if not any(issue.startswith("tabular-q-learning:") for issue in issues):
        pytest.fail("The missing tabular learner was not reported.")
    if not any(issue.startswith("a2c:") for issue in issues):
        pytest.fail("The missing playback entry was not reported.")


def test_release_passes_without_hardware_entries(
    matrix: Matrix,
) -> None:
    """Accept matching simulator and Viewer evidence on its own."""
    if issues := problems(matrix, release="v1.2.3"):
        pytest.fail(f"Matching software evidence was rejected: {issues}")


def test_release_requires_current_simulation_and_playback(
    matrix: Matrix,
) -> None:
    """Reject stale Viewer results and partial simulation evidence."""
    perception = matrix["lane-segmentation"]
    perception["duckiematrix"] = {
        "status": "partial",
        "evidence": "Offline replay",
    }
    perception["viewer"]["release"] = "v1.2.2"
    if issues := problems(matrix):
        pytest.fail(f"Partial evidence should remain visible: {issues}")
    issues = problems(matrix, release="v1.2.3")
    if issues != [
        "lane-segmentation/duckiematrix: partial (Offline replay)",
        "lane-segmentation/viewer: evidence is for v1.2.2, not v1.2.3",
    ]:
        pytest.fail(f"Expected both software evidence gaps: {issues}")
