# Tabular Q-learning in the Duckiematrix

Train a Duckiebot lane follower without a neural network. This is a
**simulator lane telemetry** baseline, not a camera-only learner. It bins
the current lateral offset and heading error from Gym Duckiematrix,
selects one of five forward wheel pairs, and learns from the simulator's
lane-following reward. It does not use expert actions.

## Train and execute a policy

From the repository root, install the `duckiematrix` extra into a Python
virtual environment:

```sh
python -m pip install ".[duckiematrix]"
```

In another terminal, launch the `loop` map in Gym mode with a dedicated
Engine and Renderer:

```sh
dts matrix run --standalone --gym --embedded --map loop
```

Once the Renderer connects, run:

```sh
python -m duckietown_machine_learning.workloads.tabular_lane train lane-q.json \
  --steps 384 --seed 7 --reset-pose 1.208 0.186 0.10
python -m duckietown_machine_learning.workloads.tabular_lane execute lane-q.json \
  --steps 96 --seed 17 --reset-pose 1.208 0.186 0.10
```

These commands train and evaluate from one corner approach on `loop`, not
over a full lap. For broader coverage, train longer and vary the starts.

For `train`, `--steps` is the minimum number of action transitions across
all environments, excluding reset-only rows. For `execute`, it is the
maximum number per environment: execution runs one greedy episode per
environment and reports mean return. Use `--port` for a nondefault Engine
port, or repeat `--reset-pose X Y YAW` to sample poses (yaw is in radians).
On a map with authored lane starts, use `--lane-starts` instead of explicit
poses to vary the starting position and heading.

The JSON checkpoint contains a versioned `values` table. Rows group
lateral offset bins first, then heading bins; the last row is for a
missing lane. Columns represent straight, mild left/right, and strong
left/right, in that order. Unseen states start with equal values, so
greedy execution initially prefers straight. Training does not overwrite
an existing checkpoint.

This recipe runs on the CPU and does not use PyTorch. It is not a
Realtime or physical driving policy.

### Record a Viewer replay

Use one Gym environment and an updated Machine Learning Viewer:

```sh
python -m duckietown_machine_learning.workloads.tabular_lane execute lane-q.json \
  --steps 96 --seed 17 --reset-pose 1.208 0.186 0.10 --record lane-q.zip
dts ml view lane-q.zip
```

The ZIP records the actual lane offset, heading error, requested wheels, and
transition outcome. The camera frame is context only; the policy does not read
it. Scroll the **Q-table** in the **Policy** card to
inspect every state and action, including states not visited in the replay.
The highlighted row and cell follow the recorded decision as you step or seek.
Use **Show active state** to return after browsing other rows. The table comes
from the loaded policy, not from inference over the replay.

The replay has no network or optimizer panel and opens without an Engine or
checkpoint. Recording requires at least two decisions and never replaces an
existing file. See [the export format](./viewer-integration.md#policy-tables)
to include a table for your own algorithm.

## Use the learner on another task

```python
from duckietown_machine_learning.reinforcement_learning.q_learning import (
    TabularQLearning,
)

learner = TabularQLearning(state_count=3, action_count=2, seed=7)
action = learner.act(0, epsilon=0.1)
learner.update(0, action, reward=1.0, next_state=1, terminated=False)
print(learner.action_values(0))
```

Provide zero-based state and action indices. When an episode is
truncated, pass the actual final observation as `next_state`, not the
subsequent reset state. Only termination suppresses bootstrapping.

### Compare with a random policy in CliffWalking

The [CliffWalking example](./examples/cliff_walking.py) uses the same
Python learner without an Engine. From the repository root, run:

```sh
python -m pip install ".[benchmarks]"
python docs/src/examples/cliff_walking.py
```

The example trains with a fixed seed, then reports mean return and goal
completions for the greedy learned policy and a seeded random policy.
Both are evaluated from the same starts with the same 200-step time
limit, and neither learns during evaluation.

- [Watkins and Dayan, *Q-learning* (1992)](https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html)
- [Gymnasium: Cliff Walking](https://gymnasium.farama.org/environments/toy_text/cliff_walking/)
