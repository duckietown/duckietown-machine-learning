# Native Duckiematrix: camera lane following

Native Renderer `DTSW-7149-test`, embedded `loop` map, four environments.
One CPU training seed (7) and 2,048 requested transitions per learner.
Each saved policy is reloaded and driven from RGB frames alone for up to 240 ticks (6 s) from each of four held-out corner starts.

| Policy | Transitions | Expert labels | Corner exits | Departures | Off-road | Mean signed progress (cm) | Mean lateral error (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `expert` | - | - | 4/4 | 0 | 0 | +76.67 | 2.98 |
| `straight` | - | - | 0/4 | 4 | 4 | +26.94 | 10.34 |
| `a2c` | 2,048 | 0 | 0/4 | 1 | 0 | +3.29 | 4.73 |
| `bc` | 2,048 | 2,048 | 4/4 | 0 | 0 | +76.72 | 2.62 |
| `dagger` | 2,048 | 2,048 | 4/4 | 0 | 0 | +77.03 | 2.35 |
| `ddpg` | 2,048 | 0 | 0/4 | 4 | 4 | +26.83 | 10.06 |
| `dqn` | 2,048 | 0 | 1/4 | 0 | 0 | +62.03 | 3.23 |
| `ppo` | 2,048 | 0 | 4/4 | 4 | 0 | +71.56 | 4.41 |
| `sac` | 2,048 | 0 | 0/4 | 0 | 0 | +2.51 | 1.07 |
| `td3` | 2,048 | 0 | 0/4 | 4 | 4 | +26.82 | 10.04 |

- A corner exit requires reaching the intended outgoing straight with at least 45 degrees of forward lane turn and no prior departure. A policy can still depart after its exit.
- Signed progress projects displacement onto the previous tracked lane tangent up to (but not including) the first departure. A departure is more than 10 cm of lateral error or a Gym off-road termination.
- Lateral error is the mean of per-episode means. Those means include the start and all road frames, including after a lateral departure, but not off-road or reset-only frames.
- The lane expert uses pose-derived errors; equal-wheel driving holds both wheels at 0.55. Imitation receives one label per transition; the discrete action space quantizes each wheel to five evenly spaced values in `[-1, 1]`.

These are short-horizon results at one budget, not evidence of full-lap reliability, generalization to new maps, or learner correctness or superiority.

[Raw data, poses, and build provenance](duckiematrix-loop.json).
