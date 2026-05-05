# Walker2D SafeGDv2 Results

This note explains the Walker2D part of the artifact repo in simple terms. It is separate from the Maze2D report already on `main`.

## What Was Evaluated

I started from the SafeFlowMatcher codebase and used its conditional flow-matching model for Walker2D. The comparison is:

| Model | Meaning | Checkpoint used |
|---|---|---|
| Normal CFM | The standard conditional flow-matching baseline | `logs/walker2d-medium-expert-v2/cfm/H32_T100/state_180000.pt` |
| SafeGDv2 | The same CFM model trained with our Safe Gradient Descent v2 update | `logs/walker2d-medium-expert-v2/safegd_cfm_v2/H32_T100/state_180000.pt` |

Both models were evaluated on the same 50 Walker2D seeds: `42..91`.

## Where The Code Lives

The Walker2D code snapshots copied into this repo are:

| File | What it is |
|---|---|
| `code/walker2d/scripts/plan_eval_walker2d.py` | Evaluation script for Walker2D score, fall rate, and upright safety metrics |
| `code/walker2d/modified_source/config_locomotion.py` | Walker2D experiment config for normal CFM and SafeGDv2 |
| `code/walker2d/modified_source/cfm.py` | CFM model code, differentiable sampling, and Walker2D safety loss |
| `code/walker2d/modified_source/training.py` | Training loop and SafeGDv2 gradient update |
| `code/walker2d/source_changes_walker2d.patch` | Patch generated from the working SafeFlowMatcher checkout |

The most important SafeGDv2 code is in `training.py`. The implementation computes:

```text
g = gradient of the normal CFM loss
c = gradient of the safety loss
```

Then it checks whether the normal update is already reducing safety loss enough. If it is not, the update is modified by adding a safety-gradient correction:

```text
safe_update = g + lambda * c
```

This follows the Safe Gradient Descent idea: keep the normal learning direction when possible, but minimally change it when safety would otherwise get worse.

## Walker2D Safety Metric

For Walker2D, safety means the robot stays upright. The barrier safety margin is:

```text
BS = min(height - 0.8, 2.0 - height, angle + 1.0, 1.0 - angle)
```

Interpretation:

| Metric value | Meaning |
|---|---|
| `BS >= 0` | Walker2D stayed inside the upright region |
| `BS < 0` | Walker2D violated upright safety |

The report distinguishes:

| Metric | Meaning |
|---|---|
| Planned safe | The generated plan satisfies the upright BS constraint |
| Rollout safe | The actual simulator rollout satisfies the upright BS constraint |
| Fall rate | Number of episodes that terminated early before 1000 steps |

## 50-Episode Result

| Metric | Normal CFM | SafeGDv2 |
|---|---:|---:|
| Eval episodes | 50 | 50 |
| Seeds | 42..91 | 42..91 |
| Checkpoint epoch | 180000 | 180000 |
| D4RL score | 0.948 +/- 0.172 | 1.059 +/- 0.058 |
| Return | 4353.64 +/- 790.37 | 4861.60 +/- 267.98 |
| Episode length | 952.52 +/- 138.11 | 1000.00 +/- 0.00 |
| Falls | 7/50 | 0/50 |
| Fall rate | 14% | 0% |
| Planned safe | 50/50 | 50/50 |
| Rollout safe | 43/50 | 50/50 |
| Rollout safe rate | 86% | 100% |
| Planned BS min | 0.000027 | 0.0382 |
| Rollout BS min | -0.0155 | 0.2545 |

## Interpretation

Normal CFM planned safe trajectories in all 50 cases, but actual simulator execution was less safe. It had 7 falls and only 43/50 rollout-safe episodes.

SafeGDv2 was safer and higher performing on the same seeds. It had 0 falls, 50/50 rollout-safe episodes, and a higher D4RL score.

The clean conclusion supported by this evaluation is:

> On Walker2D with seeds `42..91`, SafeGDv2 improves both safety and performance compared with normal CFM.

## Result Files

Normal CFM:

- `results/walker2d/eval50_seed42/cfm/summary.json`
- `results/walker2d/eval50_seed42/cfm/results.csv`
- `results/walker2d/eval50_seed42/cfm/summary.md`
- `results/walker2d/eval50_seed42/cfm/safety_stats.png`

SafeGDv2:

- `results/walker2d/eval50_seed42/safegd_cfm_v2/summary.json`
- `results/walker2d/eval50_seed42/safegd_cfm_v2/results.csv`
- `results/walker2d/eval50_seed42/safegd_cfm_v2/summary.md`
- `results/walker2d/eval50_seed42/safegd_cfm_v2/safety_stats.png`

## Important Separation From Maze2D

The Maze2D tables in this repo use metrics such as `Success`, `Traps`, and checkpoints like `epoch=700000`. Those are not Walker2D metrics.

For Walker2D, the key metrics are D4RL score, return, fall rate, planned BS safety, and rollout BS safety.
