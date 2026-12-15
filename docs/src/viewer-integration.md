# Integrate a custom algorithm with the Machine Learning Viewer

The Viewer reads recorded data, not learner implementations. An independent
program can export a compatible artifact and open it with `dts ml view` without
registering an algorithm, sharing a checkpoint, or accessing the Viewer source.
Use a DTS release and Viewer image that support the artifact version.

| What you want to inspect | What the Viewer accepts today |
| --- | --- |
| One decision or a comparison | Saved Gym decision JSON. Use `dts ml view first.json second.json` to compare two decisions. |
| A sequence of Gym decisions | A Gym recording ZIP for one environment. |
| Realtime execution | A lane recording ZIP with camera frames, measured poses, timestamps, and requested actions. |
| Benchmark results | The structured reports produced by `dts ml benchmark`, not arbitrary metrics JSON. |
| An independent program while it runs | No public live attachment API. The built-in Gym mode commands use an internal publisher for `--viewer`. |

The Gym format is specific to Duckiebot data. It requires either pooled RGB
policy inputs or named numeric observations, and two wheel requests per
decision. An action without wheel requests or a metrics-only run does not fit
this format. Do not substitute dummy images or wheel requests for missing data.
Full camera frames and outcomes are optional.

Choose the observation representation that fits the policy, not the
algorithm name. A neural policy can read images, pose estimates, or other
numeric features as long as they match its model; a tabular policy can use a
discrete state derived from those observations. Record the values passed to
the policy **after** preprocessing. Record a pose as a policy input only if
the policy consumed it, and label its source and reference frame. Simulation
ground truth and a pose estimated by a physical robot are not interchangeable
without compatible units, conventions, and preprocessing.

Use observations, decisions, and outcomes where they apply; keep the run
description and playback controls in the same place. Add a view for what
explains the decision, not for the algorithm's name:

| Policy or run | Useful evidence to capture |
| --- | --- |
| Tabular policy | State definitions, action labels, the value table, and the actual lookup for each decision. |
| DQN | Q-values for the observed state, the selected action and exploration source, and the online and target networks. These scores are not a table of states. |
| PPO or A2C | Action logits or distribution parameters, the sampled action, and a value estimate. Include rollout and loss summaries when measured during training. |
| SAC, TD3, or DDPG | The actor output and requested action, including sampling or action noise, and the critic or critics when evaluated. |
| Behavioral cloning or DAgger | The learner's prediction, the expert label when recorded, and which one supplied the action. DAgger can also benefit from tracking disagreements over time. |
| Benchmarks | The evaluation setup, baseline and trained metrics, and variability across runs; no invented decisions or network data. |

These are inspection targets, not fields that every recorder provides.
Show a network, table, or optimizer view only if the corresponding data was
captured.

## Release compatibility

The [compatibility matrix](../../benchmarks/runtime-compatibility.toml) tracks
Duckiematrix execution and Viewer playback for one reference workload per
supported algorithm. Physical robot validation is not part of this check.

Add a row for new workloads outside the `dts ml` policy commands, too.
For example, a lane perception model should record its predictions and task
metrics from simulated sensor data without having to drive the robot. If
the Viewer cannot open its output without fabricated fields, playback is
blocked until it supports a suitable artifact format.

Link the simulator recording and Viewer playback results. Specify the
candidate tag, model or table checksum when applicable, preprocessing,
simulator and Viewer builds, and results against the workload's acceptance
criteria. Historical recordings and browser regressions are useful checks,
not evidence that the candidate ran in the simulator.

Mark each entry `verified` only when its `evidence` points to the reviewed
candidate results and `release` names the tag tested. Other entries retain a
reason and one of `partial`, `unverified`, or `blocked`. From the repository
root with the library installed:

```sh
python benchmarks/runtime_compatibility.py
python benchmarks/runtime_compatibility.py --release vX.Y.Z
```

The first check keeps the inventory complete in development CI. The second
reports outstanding Duckiematrix and Viewer evidence and runs on package
tag builds. Run it before publishing.

## Try a non-neural policy

From the repository root, run the
[standard-library exporter](./examples/export_viewer_gym.py) with a new output
directory:

```sh
python docs/src/examples/export_viewer_gym.py viewer-demo
dts ml view viewer-demo/rule-policy.json
dts ml view viewer-demo/rule-policy.zip
```

The example chooses between two actions based on which side of a synthetic
pooled image is brighter. It does not open an Engine, train a model, or send
commands. The Viewer shows Observation and Action, with no Policy, Outcome,
or Optimizer. In the ZIP, **Next sample** advances to step 2 and changes the
chosen action index from 0 to 1.

## Gym decision JSON

Use the [Gym export JSON Schema](./schemas/gym-viewer.schema.json) for structural
checks. It targets session versions 2 (RGB), 3 (legacy numeric), and 4
(declared observation). A standalone snapshot wraps a session and decision
as follows:

```text
kind: "gym-decision"
schema_version: <same version as the session>
session: <session object>
decision: <decision object>
```

### Session object (version 2)

| Field | Value |
| --- | --- |
| `schema_version` | `2`. |
| `session`, `run`, `algorithm` | Strings identifying the session, run, and algorithm. Pick a session ID once per run and reuse it for all its samples. `algorithm` is a label, not a registered learner name. |
| `environments` | Nonempty array of objects with `name` (string), `port` (positive Engine port), and `environment` (nonnegative environment index). These identify the recording's origin; playback does not connect to the Engine. |
| `feature_shape` | `[3, height, width]` with positive integer dimensions. |
| `action_space`, `action_mapping` | Strings describing the action type (usually `discrete` or `continuous`) and what the action values mean. |
| `networks` | Array of network descriptions. Use `[]` for a policy with no network to display. |

### Decision object (version 1)

| Field | Value |
| --- | --- |
| `schema_version` | `1`, independently of the session and snapshot versions. |
| `session`, `slot` | The session ID string and the zero-based **position in `environments`**, not the row's `environment` value. |
| `step`, `model_revision`, `time_s` | Positive integer step, nonnegative integer model revision (use `0` for an unchanged policy), and Finite monotonic time in seconds. |
| `features` | Exactly `3 * height * width` numbers. Flatten each channel row by row, in red, green, blue order. Use values in `[0, 1]` for the RGB preview. |
| `source`, `strategy` | Strings describing who chose the action and how. |
| `action`, `wheel_requests` | `action` is a nonnegative integer index or a nonempty numeric vector. `wheel_requests` is exactly two numbers in left, right order. These are requests, not measured actuation. |
| `activations` | Object keyed by network ID and then layer ID, with flat activation arrays. Use `{}` if none were captured. |

Optional decision fields:

- `frame`: `{width, height, rgb}`. `rgb` is base64-encoded, interleaved RGB bytes
  in row order, not a PNG or JPEG. The decoded length must be
  `width * height * 3`. Omit the field or use `null` if no frame was captured.
- `outcome`: `episode` and `episode_step` (positive integers), `reward` and
  `episode_return` (numbers), `terminated` and `truncated` (booleans), and
  `lane_progress_m` and `episode_progress_m` (numbers or `null` when unmeasured).
  Omit the whole object if there is no recorded transition outcome.
- `parameters`: optional previews keyed by network ID and then layer ID. A
  `Linear` layer preview has a `weights` matrix in output-by-input order and
  `bias`, which may be `null`. Use a preview width of 5 or 16 for a layer:
  the matrix is `min(outputs, width)` by `min(inputs, width)`, and its bias,
  when present, has one value per row.

Each network description has `id`, `label`, `output` and an ordered `layers`
array. Layers have `id` and `type`; give `Linear` layers integer `inputs` and
`outputs` widths for connection inspection. Use the same IDs in activations
and parameter previews. The Viewer draws sequential layer previews, not
arbitrary model graphs. It traces pooled observation inputs only for the
conventional network IDs `actor`, `policy`, `q`, and `value` when the widths
match.

### Numeric observations (session version 3, decision version 2)

For saved policies that read numeric observations instead of RGB, replace
`feature_shape` with `observation_labels`: 1 to 16 nonblank labels in input
order. Use `networks: []` for this format. There is no live telemetry attachment.

Use decision `schema_version: 2`, with one number per label in `features`.
Use `null` for an unmeasured value and `{}` for `activations`. An optional
`frame` is labeled as camera context, not a policy input. If your policy scores
discrete actions, include `action_values`: 1 to 32 finite scores in zero-based
action order. The selected `action` must index that array. The source,
requested wheels, outcome, and playback fields are unchanged.

### Declared observations (session version 4, decision version 2)

For new captures, replace `feature_shape` or `observation_labels` with an
`observation` object. Declare the actual inputs independently of `networks`
and `policy_table`. Use `networks: []` if there is no network to display.

| Field | Value |
| --- | --- |
| `kind: "numeric"` | `fields` has 1 to 16 objects in input order. Each has a `name` and optionally a `unit`, such as `{"name": "Yaw", "unit": "rad"}`. Use one number per field in `decision.features`. Use `null` for an unmeasured value; if the policy was given a replacement value, record the replacement. An optional `frame` is camera context only. |
| `kind: "pooled-rgb"` | `shape` is `[3, height, width]`. Encode `decision.features` as for version 1 (flattened red, green, then blue). |
| `source`, `coordinate_frame`, `preprocessing` | Optional descriptions of the sensor or estimate, reference frame, and encoding (including normalization and missing-value handling). |
| `input_networks` | Optional list of unique network IDs that take these features directly. Do not list a network that takes a different input, such as a critic that also receives the action. If the network starts with a `Linear` layer, its input width must match the feature count. |

Names, units, and descriptions are nonblank and at most 128 characters each.
Use decision `schema_version: 2` and record activations and parameter previews
with their network and layer IDs just as in an RGB capture. If nothing was
captured for a network, do not invent values. As in version 3, optional
`action_values` are indexed by the chosen discrete action.

#### Try a neural policy that reads lane pose

Start a Gym Engine with one environment on the `loop` map, and wait for its
Renderer:

```sh
dts matrix run --standalone --gym --embedded --map loop
```

In the library's Python environment, from the repository root, run:

```sh
python docs/src/examples/record_lane_pose.py lane-pose.zip
dts ml view lane-pose.zip
```

The [recorder](./examples/record_lane_pose.py) trains a Behavioral Cloning
policy on Duckiematrix lane offset, heading error, and a lane-detected flag.
In the Viewer, **Observation** shows these numeric inputs and a context-only
camera; **Policy** shows the network and its recorded activations and
parameter previews. A physical implementation would need compatible measured
or estimated lane observations. This example uses simulator ground truth
and does not change the Realtime recording format or verify a physical run.

### Policy tables

For a fixed tabular policy, include an optional `policy_table` in the saved
session (version 2, 3, or 4). The table is stored once, not repeated in each sample.
It is a data capability independent of the `algorithm` label.

| Field | Value |
| --- | --- |
| `label` | Display name, for example `Q-table`. |
| `model_revision` | Nonnegative integer revision that matches every decision in the capture. |
| `action_labels` | 1 to 32 names in zero-based action order. |
| `state_labels` | Optional name or description for each row, in zero-based state order. |
| `values` | 1 to 256 rows of finite numbers, with exactly one column per action label. |

Labels must be nonblank and at most 128 characters. Every decision must include
`table_state`, the zero-based row index, and an integer `action` indexing the
columns. The selected action need not be the highest-valued one. If the
decision also includes `action_values`, they must equal the recorded row.
Do not use a fixed table to represent a policy whose values change during
the capture. Older captures without `policy_table` still show whatever
decision data was recorded; unrecorded rows are not reconstructed.

The Viewer shows the full table in the **Policy** card between **Observation**
and **Action**, highlighting the current state and the actual chosen action.
Captures with both a table and a network can switch between them in the same
slot. This extension is for saved Gym artifacts; the Realtime lane recording
format does not yet include policy tables.

Use finite JSON numbers (no `NaN` or infinities). Write integer fields as JSON
integers, not floats. The pooled observation and optional full frame each
have a limit of 4,194,304 pixels. A snapshot may be at most 8 MiB.

## Gym recording ZIP (`duckietown-gym-recording-v1`)

Write a `manifest.json` at the archive root and one bare **decision object**
per entry, without the standalone snapshot wrapper:

```text
manifest.json
samples/000000.json
samples/000001.json
...
```

The manifest has `format: "duckietown-gym-recording-v1"`, the same `session`
object described above, a single environment `slot`, and `steps`: an array of
2 to 1,024 `{step, time_s}` rows. Step numbers must strictly increase; times
must not decrease. Number entry names by zero-based position in `steps`, not
by the Gym step. Each entry must match its row's `step` and `time_s`, the
manifest's `slot`, and the session ID. Do not include extra entries, including
explicit directory entries. The manifest is limited to 64 KiB and each
decision to 8 MiB, before ZIP compression.

The manifest can also include `updates`: up to 120 optimizer samples. Each
has a positive, strictly increasing `model_revision`, a `time_s`, a `losses`
object mapping names to numbers, a number `gradient_max`, and a numeric array
`weight_max_by_group`. Omit `updates` or use `[]` when optimizer data is not
available.

### Validate an export

With `jsonschema` installed in your Python environment, you can check the
example's JSON without running the Viewer:

```sh
python - <<'PY'
import json
from pathlib import Path
from zipfile import ZipFile

from jsonschema import Draft202012Validator

schema = Path("docs/src/schemas/gym-viewer.schema.json")
validator = Draft202012Validator(json.loads(schema.read_text(encoding="utf-8")))
output = Path("viewer-demo")
validator.validate(json.loads((output / "rule-policy.json").read_bytes()))
with ZipFile(output / "rule-policy.zip") as recording:
    for name in recording.namelist():
        validator.validate(json.loads(recording.read(name)))
PY
```

The schema checks JSON structure. It cannot verify relationships between
fields or entries (such as pixel counts, preview dimensions, session IDs,
and matching timeline rows) or byte limits. Open your artifact in the Viewer
and step through every sample to check playback; ZIP samples are read on demand.

## Realtime lane recording ZIP (`duckietown-lane-recording-v1`)

For a built-in Realtime run, use `dts ml execute` with `--realtime` and
`--record` to write the archive. For a compatible external producer:

- `manifest.json` has `format: "duckietown-lane-recording-v1"`,
  `clock: "monotonic"`, `action_source: "policy_request"`, and `samples`, an
  integer count from 1 to 100,000. The built-in recorder also includes
  `forward_limits` and `wheel_calibration` metadata.
- For each zero-based index use `samples/000000.npy` and
  `samples/000000.json`, incrementing the six-digit number. Do not add ZIP
  directory entries or other files. Frames are NumPy format 1.0 `uint8`
  arrays of shape `[height, width, 3]`, with at most 4,194,304 pixels and no
  pickle. The manifest and each sample JSON are limited to 64 KiB before
  ZIP compression.
- Each sample JSON contains `pose` (`x_m`, `y_m`, `yaw_rad`),
  `frame_time_s`, `pose_time_s`, and `command_time_s` on the same monotonic
  clock, `normalized_action` (a two-number array of normalized throttle
  and turn), and `wheel_commands` (a two-number array of requested left
  and right wheel values).

Realtime playback shows recorded state, not an outcome. Its wheel requests
are not proof of actuation, and the archive does not contain rewards or
optimizer updates.
