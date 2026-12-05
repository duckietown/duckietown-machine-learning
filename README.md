# Duckietown Machine Learning

Machine learning algorithms for Duckietown.

Train reinforcement and imitation learning policies with PyTorch. The
learners are independent of any robot, simulator, or environment. The
base install has no runtime dependencies.

## Install from source

Use Python 3.12 or newer in a virtual environment:

```sh
python -m pip install .
python -c "import duckietown_machine_learning"
```

## Package layout

The wheel provides one public Python package, `duckietown_machine_learning`.
Its `reinforcement_learning` and `imitation_learning` subpackages group
algorithms by learning paradigm, with one module per algorithm:

- `reinforcement_learning`: `ppo` and `a2c` (on-policy); `sac`, `td3`,
  `ddpg`, and `dqn` (off-policy). Install `.[rl]` for these learners.
- `imitation_learning`: `behavioral_cloning` and `dagger`. Their learner
  APIs use PyTorch without Gymnasium or TorchRL.

Names beginning with an underscore are internal, even when shared by
several modules.

Tests live alongside the runtime package in
`src/duckietown_machine_learning_tests/`, following the Duckietown library
template. The runtime package and its subpackages ship in the wheel; the
test package does not.

## Algorithms

| CLI name | Policy space | Update |
| --- | --- | --- |
| `ddpg` | Continuous | Deterministic actor, one critic, and soft targets |
| `ppo` | Continuous or discrete | PPO-Clip; reuse a rollout with fixed behavior probabilities |
| `a2c` | Continuous or discrete | Synchronous actor-critic; one update per rollout |
| `sac` | Continuous | SAC v2; twin critics and learned entropy temperature |
| `td3` | Continuous | Twin critics, smoothed target actions, and delayed policy updates |
| `dqn` | Discrete | Uniform replay and a hard target copy; not Double DQN |
| `bc` | Continuous or discrete | Regress or classify offline expert actions |
| `dagger` | Continuous or discrete | Refit BC on accumulated expert labels, including states the learner visits |

Each module links its algorithm references. Models take FP32 observations.
Continuous actions are normalized to `[-1, 1]`; discrete actions are
zero-based integer indices. The task adapter maps actions to its own
bounds or controls.

- **PPO and A2C:** The actor outputs categorical logits or Gaussian means
  followed by raw scales. Use `sample()` to obtain the exact action, its
  log probability, and the behavior value. Keep `RolloutBatch` time-major
  `(time, replicas)` through generalized advantage estimation. A time
  limit bootstraps from its final frame but ends the trace; a true
  termination does not bootstrap. Omit reset-only rows from learning.
- **DDPG, SAC, TD3, and DQN:** Build a `ReplayBatch` from uniformly sampled
  transitions and pass it to `update(batch)`. Store the executed action
  and its actual next observation, not the reset observation. Time limits
  still bootstrap from the final observation; true terminations do not.
  Omit reset-only rows. The continuous learners take a critic that
  receives an observation and action; DQN's model gives one Q-value per
  action.
- **BC and DAgger:** Pass `DemonstrationBatch` expert actions, not the
  student's commands. BC can fit recorded data and evaluate held-out
  labels without an environment. DAgger keeps expert labels even when
  the student acted. Its checkpoint restores the student and optimizer,
  not the accumulated demonstration dataset.

### Learner checkpoints

`state_dict()` returns model and optimizer state, including target networks
where applicable. Serialize or deep-copy it to keep a snapshot across
updates. Restore it with `load_state_dict()` on a learner with the same
algorithm, model architectures, and training settings. Learner checkpoints
do not include replay buffers, random state, or environment state.

## Validation and benchmarks

All eight algorithms are available to `dts ml test` and
`dts ml benchmark`. You can also run the same workloads directly:

```sh
python -m pip install '.[rl]'
python -m duckietown_machine_learning.workloads test sac --device cpu
python -m pip install '.[rl,benchmarks]'
python -m duckietown_machine_learning.workloads benchmark ppo --device cpu
```

`test` checks real optimizer updates, action placement on the requested
device, and checkpoint reload. `benchmark` trains with one seed and
compares the initial and trained policies on the same five held-out
starts. It requires the `benchmarks` extra and emits a common JSON report
with actual transitions, updates, mean return improvement, and the pass
threshold.

For `--device mps`, set `PYTORCH_ENABLE_MPS_FALLBACK=0` before launching
Python so the workload cannot silently fall back to CPU.

### Measured CPU results

The [benchmark generator](benchmarks/run.py) runs every recipe using the same
training code as the individual CLI workloads. To refresh the table and
[raw results](benchmarks/gymnasium-cpu.json), run from this checkout. The
editable install ensures the generator uses any local changes to the learners.

```sh
python -m pip install -e '.[rl,benchmarks]'
python benchmarks/run.py
python benchmarks/run.py --check  # Verify the generated table without training
```

<!-- BENCHMARK-RESULTS:START -->

CPU run with Python 3.12.3, PyTorch 2.7.1, and Gymnasium 1.3.0.
Training: 8 replicas, seed 7.
Evaluation reset seeds: 101, 102, 103, 104, 105.

| Task | Learner | Transitions | Expert labels | Initial mean | Trained mean | Gain | Minimum gain | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `CartPole-v1` | `a2c` | 20,004 | 0 | 9.20 | 371.60 | +362.40 | +75 | Pass |
| `CartPole-v1` | `bc` | 4,000 | 4,000 | 9.20 | 500.00 | +490.80 | +100 | Pass |
| `CartPole-v1` | `dagger` | 4,000 | 4,000 | 9.20 | 500.00 | +490.80 | +100 | Pass |
| `CartPole-v1` | `dqn` | 6,004 | 0 | 9.20 | 147.60 | +138.40 | +75 | Pass |
| `CartPole-v1` | `ppo` | 12,005 | 0 | 9.20 | 372.40 | +363.20 | +75 | Pass |
| `Pendulum-v1` | `a2c` | 48,000 | 0 | -1289.88 | -1095.39 | +194.49 | +150 | Pass |
| `Pendulum-v1` | `bc` | 4,000 | 4,000 | -1313.79 | -827.74 | +486.05 | +200 | Pass |
| `Pendulum-v1` | `dagger` | 4,000 | 4,000 | -1313.79 | -283.29 | +1030.51 | +200 | Pass |
| `Pendulum-v1` | `ddpg` | 12,000 | 0 | -1313.79 | -159.58 | +1154.22 | +200 | Pass |
| `Pendulum-v1` | `ppo` | 64,000 | 0 | -1289.88 | -911.08 | +378.81 | +150 | Pass |
| `Pendulum-v1` | `sac` | 12,000 | 0 | -1289.88 | -144.97 | +1144.91 | +200 | Pass |
| `Pendulum-v1` | `td3` | 12,000 | 0 | -1313.79 | -144.66 | +1169.14 | +200 | Pass |

<!-- BENCHMARK-RESULTS:END -->

`CartPole-v1` uses discrete actions; `Pendulum-v1` uses continuous actions.
Return is the sum of rewards in an evaluation episode; higher is better,
even on Pendulum where returns are negative. Gain is the trained minus the
initial mean return on the same starts. Transitions count actual training
steps, which can exceed the requested budget when the collector finishes a
batch. BC and DAgger get one expert label per valid transition, even when
DAgger lets the learner act. The JSON retains individual evaluation returns
and counts of expert-driven steps and optimizer updates.

Passing means meeting the recipe's minimum improvement. The generator records
all measured results and exits nonzero if any case misses that threshold.
The budgets and access to expert labels differ; with one training seed,
this is a learning check, not an algorithm ranking or a test of Duckiematrix
lane-following.

### CPU versus an accelerator on the same host

With the paired workload installed, select `cuda`, `mps`, or `xpu`. For
example, on a Mac with Metal support:

```sh
dts ml benchmark --compare --device mps
```

In the dev container, DTS delegates this fixed job to the configured native
runner. Both devices use the same host Python environment. Ordinary
`--device cpu` benchmarks still run where DTS is invoked. DTS disables CPU
fallback for MPS.

To run and publish straight from a checkout on the accelerator host instead,
use the generator with the same device selection:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python benchmarks/run.py --compare --device mps
```

The generator runs all recipes three times on each device, alternating which
device goes first. Each pair uses the same seeds, requested training budget,
and replica count. Pass counts show how often a device met each recipe's
learning threshold. Rates are median actual transitions per second across the
three runs, including environment collection and model updates but not
evaluation. A ratio above `1x` means the accelerator was faster. Gymnasium
still runs on CPU, so this is not a GPU-only timing.

The checkout command writes `benchmarks/gymnasium-accelerator.json` and updates
only the comparison section. It leaves the CPU learning snapshot unchanged.
DTS emits the same comparison as a JSON line alongside progress output. Save
that JSON as `benchmarks/gymnasium-accelerator.json`, then run
`python benchmarks/run.py --render` to regenerate the tables without training.

<!-- BENCHMARK-ACCELERATOR:START -->

No paired accelerator measurements have been recorded yet.

<!-- BENCHMARK-ACCELERATOR:END -->

## Build and test

The development baseline matches Gym Duckiematrix and the Duckietown SDK:
Python 3.12, pytest, and Ruff/Black with a 79-character line length.

```sh
python -m pip install -r requirements.txt '.[rl]'
make lint test
```

The pytest smoke test builds a source distribution and a wheel, then installs
the base wheel in a fresh virtual environment outside the checkout. That
install does not use a package index or need PyTorch, a GPU, or a simulator.
The learner tests include analytic updates, offline imitation, and CLI
checkpoint validation. GitHub Actions and `make test-docker` use the
CPU-only PyTorch wheel.

To keep build artifacts for local use, run `python -m build`; the distributions
are written to `dist/`.

## Train and run a policy in Duckiematrix Gym

Start the simulator in one terminal, then attach ML in another. All eight
algorithms use the same commands; here is a continuous-action example:

```sh
# Terminal 1: one Engine and Renderer, two replicas
dts matrix run --standalone --gym --embedded --map loop \
  --environments 2 --no-spectator-cameras --target-frame-rate 30

# Terminal 2
dts ml train ppo --device cpu --run lane --steps 2048
dts ml execute ppo --device cpu --run lane --steps 128
```

For DQN, specify an ordered table of distinct normalized wheel pairs
explicitly. Execution uses the saved table. BC and DAgger require
`--expert lane` to train; this reference expert reads privileged lane
geometry in simulation. Their learned policies use camera features
only, and execution needs no expert:

```sh
dts ml train dqn --device cpu --run lane-dqn \
  --wheel-action 0.55 0.55 --wheel-action 0.40 0.70 --wheel-action 0.70 0.40
dts ml execute dqn --device cpu --run lane-dqn
dts ml train dagger --device cpu --run lane-dagger --expert lane
dts ml execute dagger --device cpu --run lane-dagger
```

ML discovers the replica count from the Engine. To use several Engines,
give each launcher its own `--engine-name` and `--port-offset`, then add
`--port 7501 --port 8501` to select the two DTPS ports (default: `7501`).
Each Engine can have a different replica count. Training and execution
run where `dts ml` is invoked and attach to those ports on loopback; they
do not launch a simulator or delegate to the native accelerator runner.

Training `--steps` is a minimum number of valid transitions across all
replicas; the last full batch can exceed it. Reset-only rows are not
learned from. Execution caps each replica's episode at `--steps`.
Checkpoints live in `~/.duckietown/ml/runs/` and can be loaded on a
different replica count. Earlier `duckiematrix-ddpg-v1` checkpoints
still execute with their original policy architecture. For example, append
`--seed 7 --reset-pose 0.88 0.177 0 --reset-pose 0.88 0.193 0`
to sample repeatable `loop` starts from the two supplied poses (yaw in
radians); otherwise the map's spawn is used.

The DTS commands need matching released builds of this package and
[Gym Duckiematrix](https://github.com/duckietown/gym-duckiematrix) with
the vector environment and SDK `0.4.0`. BC and DAgger training also
require Gym's `lane_errors()` method. Before publication, install
matching checkout wheels into an isolated environment with the `rl`
and `duckiematrix` extras and replace `dts ml` with
`python -m duckietown_machine_learning.workloads`. Short simulator runs
verify the train and execute path; they do not establish lane-following
quality.
