# ruff: noqa: INP001
"""Export a synthetic rule-based policy run for the Viewer."""

import argparse
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    """Write a snapshot and two-step recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory.")
    output = parser.parse_args().output
    output.mkdir(parents=True)

    session_id = uuid4().hex
    session = {
        "schema_version": 2,
        "session": session_id,
        "run": "synthetic example",
        "algorithm": "external-brightness-rule",
        "environments": [
            {"name": "synthetic environment", "port": 7000, "environment": 0},
        ],
        "feature_shape": [3, 1, 2],
        "action_space": "discrete",
        "action_mapping": "0: brighter left; 1: brighter right",
        "networks": [],
    }

    samples = []
    timeline = []
    requests = ([0.15, 0.25], [0.25, 0.15])
    for step, (left, right) in enumerate(((0.75, 0.25), (0.25, 0.75)), 1):
        time_s = (step - 1) * 0.25
        action = int(right > left)
        timeline.append({"step": step, "time_s": time_s})
        samples.append(
            {
                "schema_version": 1,
                "session": session_id,
                "slot": 0,
                "step": step,
                "time_s": time_s,
                "model_revision": 0,
                "features": [left, right] * 3,
                "source": "rule-based policy",
                "strategy": "choose the brighter side",
                "action": action,
                "wheel_requests": requests[action],
                "activations": {},
            },
        )

    snapshot = {
        "kind": "gym-decision",
        "schema_version": 2,
        "session": session,
        "decision": samples[0],
    }
    with (output / "rule-policy.json").open("x", encoding="utf-8") as file:
        json.dump(snapshot, file, allow_nan=False)

    manifest = {
        "format": "duckietown-gym-recording-v1",
        "session": session,
        "slot": 0,
        "steps": timeline,
    }
    with ZipFile(output / "rule-policy.zip", "x", ZIP_DEFLATED) as recording:
        recording.writestr(
            "manifest.json",
            json.dumps(manifest, allow_nan=False),
        )
        for index, sample in enumerate(samples):
            recording.writestr(
                f"samples/{index:06d}.json",
                json.dumps(sample, allow_nan=False),
            )


if __name__ == "__main__":
    main()
