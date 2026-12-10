# Copyright (c) 2026 Duckietown contributors

# ruff: noqa: INP001
"""Publish the Duckiematrix lane benchmark from a checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from duckietown_machine_learning.workloads._matrix_benchmark import (
    LaneBenchmark,
    measure_lane_benchmark,
    render_lane_benchmark,
)

_DIRECTORY = Path(__file__).resolve().parent
_SNAPSHOT = _DIRECTORY / "duckiematrix-loop.json"
_REPORT = _DIRECTORY / "duckiematrix-loop.md"
_MAX_PORT = 65535


def main() -> None:
    """Measure, render, or check the published Duckiematrix results."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the report.")
    mode.add_argument(
        "--render",
        action="store_true",
        help="Rebuild the report.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7501,
        help="Gym DTPS port.",
    )
    parser.add_argument("--engine-image", help="Engine image ID or digest.")
    parser.add_argument("--renderer-build", help="Native Renderer build ID.")
    args = parser.parse_args()

    snapshot: LaneBenchmark
    if args.check or args.render:
        payload = _SNAPSHOT.read_text(encoding="utf-8")
        snapshot = json.loads(payload)
    else:
        if not 1 <= args.port <= _MAX_PORT:
            parser.error(f"--port must be between 1 and {_MAX_PORT}.")
        snapshot = measure_lane_benchmark(
            args.port,
            engine_image=args.engine_image,
            renderer_build=args.renderer_build,
        )
    report = render_lane_benchmark(snapshot)
    report += f"\n[Raw data, poses, and build provenance]({_SNAPSHOT.name}).\n"
    if args.check:
        if report != _REPORT.read_text(encoding="utf-8"):
            message = "The Duckiematrix report differs from the snapshot."
            raise SystemExit(message)
    else:
        if not args.render:
            payload = json.dumps(snapshot, indent=2, allow_nan=False)
            _SNAPSHOT.write_text(payload + "\n", encoding="utf-8")
        _REPORT.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
