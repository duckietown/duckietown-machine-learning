# ruff: noqa: INP001
"""Check the inventory or enforce runtime evidence for a release tag."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from duckietown_machine_learning.workloads import _ALGORITHMS

if TYPE_CHECKING:
    from collections.abc import Mapping

_MATRIX = Path(__file__).with_name("runtime-compatibility.toml")
_TARGETS = ("duckiematrix", "viewer")
_STATUSES = ("verified", "partial", "unverified", "blocked")


def _entry_problem(entry: object, release: str | None) -> str | None:
    if (
        not isinstance(entry, dict)
        or not isinstance(status := entry.get("status"), str)
        or status not in _STATUSES
        or not isinstance(evidence := entry.get("evidence"), str)
        or not evidence.strip()
    ):
        return "expected a valid status and evidence"
    fields = {"status", "evidence"}
    if status == "verified":
        fields.add("release")
        tag = entry.get("release")
        if not isinstance(tag, str) or not tag.strip():
            return "verified evidence needs a tag"
    if entry.keys() != fields:
        return f"expected fields {', '.join(sorted(fields))}"
    if release is not None:
        if status != "verified":
            return f"{status} ({evidence})"
        if entry["release"] != release:
            return f"evidence is for {entry['release']}, not {release}"
    return None


def problems(
    matrix: Mapping[str, object],
    *,
    release: str | None = None,
) -> list[str]:
    """Report gaps in the inventory or the software release evidence."""
    required = {*_ALGORITHMS, "tabular-q-learning"}
    issues = [
        f"{name}: missing reference workload"
        for name in sorted(required - matrix.keys())
    ]
    for name, row in sorted(matrix.items()):
        if not isinstance(row, dict) or row.keys() != set(_TARGETS):
            targets = ", ".join(_TARGETS)
            issues.append(f"{name}: expected entries for {targets}")
            continue
        for target in _TARGETS:
            problem = _entry_problem(row[target], release)
            if problem is not None:
                issues.append(f"{name}/{target}: {problem}")
    return issues


def main() -> None:
    """Validate the checked-in compatibility matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="require verified Duckiematrix and Viewer evidence for TAG",
    )
    args = parser.parse_args()
    if args.release is not None and not args.release.strip():
        parser.error("--release needs a nonempty tag")
    try:
        with _MATRIX.open("rb") as source:
            matrix = tomllib.load(source)
    except (OSError, tomllib.TOMLDecodeError) as error:
        parser.exit(1, f"Cannot read {_MATRIX.name}: {error}\n")
    issues = problems(matrix, release=args.release)
    if issues:
        heading = "Runtime compatibility check failed:"
        raise SystemExit("\n".join([heading, *issues]))


if __name__ == "__main__":
    main()
