# Duckietown Machine Learning

Machine learning algorithms and reference workloads for Duckietown. The
current learners include PyTorch policies and NumPy tabular Q-learning.
The learners do not depend on a robot model, driver, or simulator.
[Duckiebot driving](#duckiebot-driving) is the current robot-specific
workload. See the [runtime release checks](docs/src/viewer-integration.md#release-compatibility)
for Duckiematrix and Viewer evidence.

## Quick start

Set up the [Duckietown Shell](https://github.com/duckietown/duckietown-shell)
(DTS), then run the check you need. On first use, DTS sets up an isolated
Python environment and installs the dependencies. These checks do not
require the Duckiematrix.

```sh
dts ml smoke       # Check the runtime with one PyTorch update
dts ml test        # Check updates and checkpoint reloads for every learner
dts ml benchmark   # Measure learning gains on every Gymnasium recipe
```

Pass a name from [Algorithms](#algorithms) to `test` or the default
`benchmark` to run just that learner. Use `--help` for command options or
`--verbose` (`-vv`) for runtime details.

### Compute devices

Commands with `--device` default to the central processing unit (CPU).
To use a supported accelerator, select the backend for your hardware:
`cuda` for NVIDIA graphics processing units (GPUs), `xpu` for Intel GPUs,
or `mps` for Apple Metal Performance Shaders (MPS). DTS reports an
unavailable device rather than silently switching to the CPU.

When a [Duckietown Workspace](https://github.com/duckietown/workspace)
host runner is configured, it handles accelerator checks and Gymnasium
benchmarks on the host. Standalone CPU runs and workloads that use the
Duckiematrix run where you invoke DTS.

## Benchmark modes and reports

| Command | What it measures |
| --- | --- |
| `dts ml benchmark` | Learning gains on Gymnasium at one training seed |
| `dts ml benchmark --multi-seed` | The same recipes across five CPU training seeds |
| `dts ml benchmark --compare --device DEVICE` | Paired CPU and accelerator runs on the same host; replace `DEVICE` with a supported accelerator backend |
| `dts ml benchmark --duckiematrix` | Camera-only Duckiebot lane following on the four-replica `loop` map, compared with expert and straight driving |

Add `--output results.json` to save a JavaScript Object Notation (JSON)
snapshot on the machine where you invoke DTS, or use `--output -` to
write it to standard output. A completed Gymnasium run saves its results
even if it misses a learning threshold.

The [Gymnasium report](benchmarks/gymnasium.md) and
[Duckiematrix report](benchmarks/duckiematrix-loop.md) use tables and link
the underlying snapshots. They measure different workloads, not a
ranking of learners.

## Algorithms

The action spaces below describe the Python library. Each workload
defines how learner actions map to controls.

| Command name | Learner | Action space | Update |
| --- | --- | --- | --- |
| `a2c` | Advantage Actor-Critic (A2C) | Continuous or discrete | Synchronous update once per rollout |
| `bc` | Behavioral Cloning (BC) | Continuous or discrete | Regress or classify expert actions |
| `dagger` | Dataset Aggregation (DAgger) | Continuous or discrete | Refit BC on accumulated expert labels, including states the learner visits |
| `ddpg` | Deep Deterministic Policy Gradient (DDPG) | Continuous | Deterministic actor, one critic, and soft targets |
| `dqn` | Deep Q-Network (DQN) | Discrete | Uniform replay and a hard target copy; not Double DQN |
| `ppo` | Proximal Policy Optimization (PPO) | Continuous or discrete | PPO-Clip; reuse a rollout with fixed behavior log probabilities |
| `sac` | Soft Actor-Critic (SAC) | Continuous | Twin critics and learned entropy temperature |
| `td3` | Twin Delayed DDPG (TD3) | Continuous | Twin critics, smoothed target actions, and delayed policy and target updates |

Each [reinforcement learning](src/duckietown_machine_learning/reinforcement_learning)
and [imitation learning](src/duckietown_machine_learning/imitation_learning)
module links to its references.

## Duckiebot driving

The included driving workflows are specific to the Duckiebot, both in
the Duckiematrix and on hardware. They use continuous controls for
learners that support them.

### Train and run in Gym mode

The included lane-following workload uses the DB21J Duckiebot adapter
from Gym Duckiematrix. This example uses the `loop` map.

Start the Duckiematrix **Engine** and **Renderer** in a separate terminal.
See the [Duckiematrix manual](https://docs.duckietown.com/ente/duckietown-manual/50-duckiematrix/introduction-to-the-duckiematrix-virtual-environment.html)
for simulator setup and the
[Gym Duckiematrix requirements](https://github.com/duckietown/gym-duckiematrix#requirements)
for protocol compatibility and system libraries. DTS installs Python
packages, not system libraries or device drivers.

```sh
# Simulator terminal
dts matrix run --standalone --gym --embedded --map loop

# Policy terminal, after the Renderer connects
dts ml train a2c --run lane
dts ml runs
dts ml execute a2c --run lane
```

Use the same learner and run name to execute a checkpoint. Runs are
saved under `~/.duckietown/ml/runs/`; choose a new name when retraining
because `train` does not overwrite checkpoints.

- BC and DAgger training require `--expert lane`. This expert uses lane
  geometry, but learned policies use only camera frames when acting.
  Execution does not need the expert.
- In the default mode, DQN training requires at least two distinct
  `--wheel-action LEFT RIGHT` pairs in `[-1, 1]`. The checkpoint preserves
  their order.
- For `benchmark --duckiematrix`, add `--environments 4` to the simulator
  launch. Use a dedicated Engine without another client stepping it.

DTS discovers the replica count. Replicas share a simulation tick within
an Engine but have independent observations, commands, and resets. The
same policy can run with a different number of replicas. To use multiple
Engines, launch them with distinct names and port offsets, then repeat
`--port` once per Engine for `train` or `execute`. The Duckiematrix
benchmark uses one Engine; set `--port` only if it uses a custom port.

For `train`, `--steps` sets a minimum total number of action
transitions, excluding reset-only rows. Training may finish a batch
beyond that count. For `execute`, `--steps` caps one episode per replica.
Use `--seed` and repeat `--reset-pose X Y YAW` to sample starting poses
in the Engine's frame (yaw in radians). Keep Engine ports unchanged when
reproducing the same draws from supplied poses.

Use `--observation-delay-steps N` with Gym mode `train` or `execute` to
delay policy images by `N` simulation steps. Each replica starts with
its own reset image and fills its own history; actions, rewards,
termination, odometry, and safety checks still use the current tick.
The default is zero. Set the delay again when evaluating a checkpoint:
it is an environment setting, not part of the policy.

### Per-episode domain randomization

With matching Gym, SDK, Engine, and Renderer builds, add an exposure or
delay range to Gym `train` or `execute`. Either or both can be enabled:

```sh
dts ml train a2c --run lane-randomized --seed 42 \
  --exposure-ev-range -0.5 0.5 \
  --observation-delay-range 0 2 \
  --domain-randomization-record episodes.jsonl
```

Exposure is a uniform offset in stops on the robot's RGB camera before
JPEG encoding. The delay is a uniform integer in the inclusive step
range. The supported bounds are `[-4, 4]` EV and `[0, 32]` steps; the
example is not a hardware calibration. A sampled delay cannot be
combined with explicit `--observation-delay-steps`, even zero.

Exposure and delay draws are keyed by seed, logical replica, and episode index.
Keep the logical Engine order in the `--port` list when changing ports.
The record path must not exist; the workload writes one JSON Lines
record per confirmed reset with its pose and settings. These flags are
Gym-only, and the sampled settings are not included in the checkpoint
or passed to the policy. Use the same flags and a new record path to
sample settings in `execute`.

To vary the route, launch one Engine per layout with distinct container
names and port offsets. `loop`, `big_loop`, and `switchback` have authored
starts in Engine builds that bundle the updated maps. For example, with
`loop` at offset 20 and `switchback` at offset 40:

```sh
dts ml train bc --expert lane --run curated --seed 42 \
  --port 7521 --port 7541 --lane-starts \
  --domain-randomization-record train-starts.jsonl
dts ml execute bc --run curated --seed 42 \
  --port 7521 --port 7541 --lane-starts \
  --domain-randomization-record execute-starts.jsonl
```

`--lane-starts` samples from each Engine's own map at reset and autoreset.
It is Gym-only and conflicts with `--reset-pose`. Use a new record file
even if you do not sample exposure or delay. To reproduce the same
start draws, keep the seed, maps, and numeric Engine ports unchanged.
The single-map `loop` benchmark does not use this option.

### Forward-only lane following

Opt in to `--forward-only` with any learner. The policy commands
nonnegative forward chassis speed and a bounded yaw rate. A stop is
allowed, and the robot can still pivot with one wheel moving backward.
The limit applies to exploration and expert actions as well as execution.

```sh
dts ml train a2c --run lane-forward \
  --forward-only MAX_MPS MAX_RADPS \
  --wheel-calibration TRACK_M LEFT_MPS RIGHT_MPS
dts ml execute a2c --run lane-forward \
  --wheel-calibration TRACK_M LEFT_MPS RIGHT_MPS
```

Replace the placeholders with the speed and turn limits, wheel track
width, and measured wheel speeds at each wheel's unit command in Gym
mode. Calibrate after any scaling by the backend; a unit command need
not correspond to full motor output.
The entire range of speed and turn combinations must fit the
calibration without wheel clipping.
Use the same calibration for all Engines in a run. DQN uses a stored
table of forward and turn actions in this mode instead of `--wheel-action`.

A forward-only checkpoint stores the limits, not the backend's
calibration. Execution requires calibration for the current backend.
In Gym mode, the runner checks net forward displacement in each
replica's body frame after each action, excluding reset teleports. It
aborts if a replica moves backward more than 0.1 millimetres in one
step or if odometry is missing or invalid. Existing checkpoints and
benchmark results retain their original wheel semantics.

### Train, run, and record in Realtime mode

Start the Engine and Renderer in Realtime mode by omitting `--gym`.
Use a dedicated simulator without another controller or
hardware-in-the-loop attachments. `--realtime` selects one Duckiebot
entity on one local Engine, for both training and execution.

```sh
# Simulator terminal
dts matrix run --standalone --embedded --map loop

# Policy terminal, after the Renderer connects
dts ml train a2c --run lane-realtime --realtime map_0/vehicle_0 \
  --forward-only MAX_MPS MAX_RADPS \
  --wheel-calibration TRACK_M LEFT_MPS RIGHT_MPS
dts ml execute a2c --run lane-realtime --realtime map_0/vehicle_0 \
  --wheel-calibration TRACK_M LEFT_MPS RIGHT_MPS --record lane-realtime.zip
```

Realtime training requires a matching SDK, Engine, and Renderer and a
simulated DB21 Duckiebot with its front camera and standard, undelayed
dynamics. All eight learners work with the same recipe options as in
Gym mode, including `--seed` and `--reset-pose`. Use `--steps` to set the
number of confirmed action transitions. A seed controls the learner
and pose selection, not the Realtime Engine's timing.

The Engine advances independently throughout training. A separate
controller keeps choosing actions from the latest usable image, including
during optimizer updates. It may reuse an image if a new one has not
arrived. The Engine holds each input until the next input is selected.
Commands run about 150 milliseconds apart plus processing and transport;
they are not synchronized to the Renderer frame rate.

The SDK reports capture and receipt times separately from odometry and
the applied wheel interval. The reward uses measured motion and duration
over that interval. Keep Engine and Renderer clocks synchronized so stale
captures can be detected. Reset waits for an image from the new episode;
neither reset nor intervals driven only to keep the robot moving during
updates count toward `--steps`. A2C and PPO collect each rollout under
one fixed policy snapshot and retain the original action scores and values.

Stale feedback, missing command refreshes, a fault, or shutdown select
zero input. Forward-only training checks measured displacement on each
physics tick. Unconfirmed input or an unhealthy release prevents
checkpoint publication. Use Gym mode for faster, repeatable benchmarks;
use Realtime mode to exercise the timing and feedback of a running system.

Realtime execution uses a forward-only checkpoint trained in either
mode. Calibrate for a unit command in Realtime mode, not the scaled
command in Gym mode. Execution uses the SDK's ordinary camera, pose,
and wheel topics without acquiring a drive lease. It attempts a zero
command on exit, and the Engine expires wheel commands if the runner
disconnects. Execution does not reset the Duckiebot or compute rewards;
`--steps` limits policy decisions rather than simulation ticks.

Omit `--record` to run without saving data. A completed recording has a
`manifest.json` with the limits and calibration. Each `samples/` entry
pairs a red, green, blue (RGB) frame in NumPy array format (`.npy`) with
its measured pose, monotonic timestamps, normalized policy action, and
sent wheel commands in a `.json` file. These are policy requests, not
confirmed actuation, expert labels, or reinforcement learning
transitions. For imitation, use the recorded frames and normalized
actions only if the recorded policy is a suitable teacher. Failed runs
do not publish a complete archive, and recordings never overwrite files.

### Transfer to a physical Duckiebot

The DTS driving commands target the Duckiematrix. To reuse the same
forward-only checkpoint on a physical Duckiebot, use
[`PhysicalLaneFollower`](src/duckietown_machine_learning/lane_following.py)
from Python with your own driver. Supply the Duckiebot's
`WheelCalibration`, a callback for normalized wheel commands, and fresh
RGB camera frames with a view comparable to training.
Supply measured `PlanarPose` samples in a fixed frame, with yaw
increasing counterclockwise from its positive x-axis. Pass both sample
times on the caller's monotonic clock. Do not use odometry inferred
from commands. Configure the sample age and reverse tolerance for the
sensors in use.

Use `run(read_sample, steps=...)` for the same feedback loop as in
Realtime mode.
The reader takes a timeout in seconds and returns a `LaneSample` or
raises if fresh feedback is unavailable. Pass `record=Path(...)` for the
same recording format. If driving with `step()` directly, call `step()`
and `stop()` serially and always call `stop()` when done. The runner
attempts a stop after stale feedback, measured reversal, or a failure,
and does not resume that instance. The robot driver must
have its own command watchdog so it stops even if the caller or
transport stops responding. The wheel model assumes each calibration
applies in both directions; verify that assumption before allowing
pivots on hardware.

The simulated and physical Duckiebot runners use the same camera
preprocessing and the same forward speed (metres per second) and yaw
rate (radians per second) contract.
That makes the checkpoint portable, but does not guarantee the policy
will generalize to a different camera view or dynamics.
Use `ForwardOnlyLimits.encode()` to convert recorded expert targets to
the same normalized action labels for imitation. The adapter does not
provide an onboard training loop. The contract prevents backward speed
targets, but sampled odometry cannot rule out slip or backward motion
between samples.

Training on immediate Gym feedback does not establish that a policy can
handle delayed feedback. For transfer experiments in either direction,
measure camera-to-controller and command-to-actuation delays on the
target setup. Compare the same checkpoints and starting conditions with
and without Gym observation delay, then in Realtime mode before trying
hardware. Compare lane departures, lateral error, and missed deadlines.
A fixed Gym delay does not reproduce command latency, timing jitter,
camera differences, or physical dynamics.

### Analyze motion and command timing offline

Use [`fit_traction`](src/duckietown_machine_learning/motion_calibration.py)
with separate fitting and validation sequences of `WheelChassisSample`.
Pair cumulative, signed wheel angles with independently measured
`PlanarPose` at the axle center on the same timeline. Pass `WheelGeometry`
from measured track width and wheel radii, and set `min_wheel_travel_m`
from the measurement resolution. Compare the uniform and per-wheel fits
with the pure-rolling baseline on the validation run. None of these
values enables slip.

Use `analyze_command_link` with one `CommandTiming` per issued pair in a
single epoch. Provide contiguous sequence numbers, synchronized issue and
pre-actuator receipt times (`None` when no receipt was recorded), the
receiver's `observed_through_s`, and the target freshness budget as
`max_age_s`. A report distinguishes late arrivals, unreceived commands
past deadline, and unresolved tail records. It neither emulates the link
nor changes the Realtime watchdog.

## Use the Python library

In a Python 3.12 or newer virtual environment, run
`python -m pip install ".[rl]"` from the checkout. The base package has
no runtime dependencies. The imitation learners need only PyTorch;
the `rl` extra adds PyTorch and the reinforcement learning dependencies.
Include `benchmarks` for Gymnasium recipes, `duckiematrix` for Gym mode,
or `realtime` for Realtime mode. Names beginning with an underscore are
internal.

The workloads feed `float32` tensors to the learner. Continuous actions
are normalized to `[-1, 1]`; discrete actions are zero-based indices.
For a different robot or task, supply your own observation
preprocessing, action mapping, and data collection. The same learner
interfaces apply.

- **PPO and A2C:** The actor outputs categorical logits or Gaussian means
  followed by raw scales. Use `sample()` to obtain the exact action, its
  log probability, and the behavior value. Keep `RolloutBatch` time-major
  `(time, replicas)` through generalized advantage estimation. Both
  termination and truncation end the advantage trace.
- **DDPG, SAC, TD3, and DQN:** Pass sampled transitions in a `ReplayBatch`
  to `update()`. The continuous learners take a critic that receives an
  observation and action; DQN gives one action value per discrete action.
- **BC and DAgger:** Pass `DemonstrationBatch` expert actions, not the
  student's commands. BC can fit recorded data without an environment.
  DAgger keeps expert labels even when the student acted.

Use the action step's actual next observation, not the reset frame.
Truncation bootstraps from the final observation; termination does not.
Mask reset-only rollout rows and exclude them from replay and demonstrations.

`state_dict()` returns model and optimizer state, including target networks
where applicable. Serialize or deep-copy it to keep a snapshot across
updates. Restore it with `load_state_dict()` on a learner with the same
algorithm, model architectures, and training settings. Checkpoints do not
include replay, demonstration datasets, random state, or environment state.

## Contributing

Run these checks from the checkout in a virtual environment:

```sh
python -m pip install -r requirements.txt ".[rl,benchmarks]"
make lint
python -m pytest src/duckietown_machine_learning_tests benchmarks
python benchmarks/run.py --check
python benchmarks/run_duckiematrix.py --check
```

The [Gymnasium publisher](benchmarks/run.py) and
[Duckiematrix publisher](benchmarks/run_duckiematrix.py) regenerate
checked-in reports. Use `--render` with either script to rebuild from
the corresponding raw snapshots without training or launching the
simulator. Regular DTS commands do not modify repository reports.

To add a learner, implement it in the matching subpackage, declare its
capabilities in the [workload registry](src/duckietown_machine_learning/workloads/__init__.py),
wire its models into the [learner factory](src/duckietown_machine_learning/workloads/_learning.py),
and add a [Gymnasium recipe](src/duckietown_machine_learning/workloads/_gym_learning.py).
Add targeted tests for the new update rule.
