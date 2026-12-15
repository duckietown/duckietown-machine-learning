# Gymnasium benchmarks

The benchmarks compare the initial and trained policies on the same
held-out starts. Gain is the change in mean episode return (reward sum).
`CartPole-v1` uses discrete actions and `Pendulum-v1` uses continuous
actions; their return scales differ. A collector can finish a batch
beyond its requested transition count. Imitation receives one expert
label per transition, including when the learner drives.

The recipes use different budgets, settings, and access to expert
labels. They test learning within a recipe, not learner rankings or
performance in [Duckiematrix](duckiematrix-loop.md).

## Single-seed CPU results

<!-- BENCHMARK-RESULTS:START -->

CPU run with Python 3.12.3, PyTorch 2.7.1, and Gymnasium 1.3.0.
Training: 8 environments, seed 7.
Evaluation reset seeds: 101, 102, 103, 104, 105.

| Task | Learner | Transitions | Expert labels | Initial mean | Trained mean | Gain | Minimum gain | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `CartPole-v1` | `a2c` | 20,000 | 0 | 9.20 | 323.00 | +313.80 | +75 | Pass |
| `CartPole-v1` | `bc` | 4,000 | 4,000 | 9.20 | 500.00 | +490.80 | +100 | Pass |
| `CartPole-v1` | `dagger` | 4,000 | 4,000 | 9.20 | 500.00 | +490.80 | +100 | Pass |
| `CartPole-v1` | `dqn` | 6,000 | 0 | 9.60 | 177.60 | +168.00 | +75 | Pass |
| `CartPole-v1` | `ppo` | 12,005 | 0 | 9.20 | 372.40 | +363.20 | +75 | Pass |
| `Pendulum-v1` | `a2c` | 48,000 | 0 | -1289.88 | -932.54 | +357.34 | +150 | Pass |
| `Pendulum-v1` | `bc` | 4,000 | 4,000 | -1313.79 | -827.74 | +486.05 | +200 | Pass |
| `Pendulum-v1` | `dagger` | 4,000 | 4,000 | -1313.79 | -283.29 | +1030.51 | +200 | Pass |
| `Pendulum-v1` | `ddpg` | 12,000 | 0 | -1313.79 | -159.58 | +1154.22 | +200 | Pass |
| `Pendulum-v1` | `ppo` | 64,000 | 0 | -1289.88 | -260.41 | +1029.48 | +150 | Pass |
| `Pendulum-v1` | `sac` | 12,000 | 0 | -1289.88 | -144.97 | +1144.91 | +200 | Pass |
| `Pendulum-v1` | `td3` | 12,000 | 0 | -1313.79 | -144.66 | +1169.14 | +200 | Pass |

[Raw measurements](gymnasium-cpu.json).

<!-- BENCHMARK-RESULTS:END -->

## CPU reliability across seeds

The sweep keeps the single-seed budgets and evaluation starts. The mean
and sample standard deviation (SD) are across per-seed mean returns.
A seed passes if the gain over its initial policy meets the minimum.

<!-- BENCHMARK-MULTI-SEED:START -->

CPU run with Python 3.12.3, PyTorch 2.7.1, and Gymnasium 1.3.0.
Training: 8 environments, seeds 109, 127, 149, 167, 191.
Evaluation reset seeds: 101, 102, 103, 104, 105.

| Task | Learner | Trained mean | Across-seed SD | Minimum gain | Seeds passed |
| --- | --- | ---: | ---: | ---: | ---: |
| `CartPole-v1` | `a2c` | 428.16 | 160.64 | +75 | 5/5 |
| `CartPole-v1` | `bc` | 500.00 | 0.00 | +100 | 5/5 |
| `CartPole-v1` | `dagger` | 500.00 | 0.00 | +100 | 5/5 |
| `CartPole-v1` | `dqn` | 215.76 | 51.11 | +75 | 5/5 |
| `CartPole-v1` | `ppo` | 340.24 | 76.09 | +75 | 5/5 |
| `Pendulum-v1` | `a2c` | -869.27 | 285.16 | +150 | 5/5 |
| `Pendulum-v1` | `bc` | -776.62 | 20.37 | +200 | 5/5 |
| `Pendulum-v1` | `dagger` | -264.81 | 62.70 | +200 | 5/5 |
| `Pendulum-v1` | `ddpg` | -502.87 | 499.82 | +200 | 5/5 |
| `Pendulum-v1` | `ppo` | -275.04 | 69.43 | +150 | 5/5 |
| `Pendulum-v1` | `sac` | -149.88 | 10.94 | +200 | 5/5 |
| `Pendulum-v1` | `td3` | -321.36 | 301.13 | +200 | 5/5 |

[Raw measurements](gymnasium-cpu-multi-seed.json).

<!-- BENCHMARK-MULTI-SEED:END -->

## CPU versus accelerator

Paired tests use the same host Python environment and three repeats per
device, alternating which device runs first. Rates are median actual
transitions per second, including collection and updates, but not
evaluation. A ratio above `1x` means the accelerator was faster.

CPU can win on small workloads. Gymnasium steps on the CPU and needs
actions every tick. Eight environments and two 64-unit hidden layers leave
little compute to offset transfers, kernel launches, and synchronization.
Measure on the target hardware rather than assuming a speedup.

<!-- BENCHMARK-ACCELERATOR:START -->

No paired accelerator measurements have been recorded yet.

<!-- BENCHMARK-ACCELERATOR:END -->

## External references

These are related results, not matched comparisons.

- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/benchmark.md#performance-of-trained-agents)
  reports final returns for `CartPole-v1` and `Pendulum-v1` with different
  budgets and more evaluation episodes.
- The `imitation` [behavioral cloning](https://imitation.readthedocs.io/en/latest/tutorials/1_train_bc.html)
  and [DAgger](https://imitation.readthedocs.io/en/latest/tutorials/2_train_dagger.html)
  tutorials use a trained PPO expert on fixed-horizon `seals/CartPole-v0`.
  These recipes use a rule-based expert on `CartPole-v1`.
