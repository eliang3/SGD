# Maze2D SafeFlowMatcher / SafeGD Status Report

## Purpose
This report summarizes the current status of my Maze2D-large evaluation comparing:

- plain CFM / flow matching
- CFM + test-time CBF ("SafeFlowMatcher" public-code implementation)
- `safe_cfm` v1
- `safegd_cfm_v2`
- `ablation_cfm`
- `ablation + safegd_cfm_v2`

The goal was to evaluate all methods on the **same 100 start/goal pairs** so the comparison is fair both visually and quantitatively.

## Main Conclusion

I now have a **fully reproducible shared-condition benchmark** for Maze2D-large using the public code/checkpoints.

The main empirical finding is:

- Under this benchmark, the public-code `CFM + CBF` implementation does **not** maintain strong rollout safety.
- Its **rollout safe rate is 34%**, which is much lower than the published SafeFlowMatcher Maze2D headline result.
- Plain `CFM` without CBF gets the **same rollout safe rate: 34%** on this benchmark.

This does **not** prove the paper is wrong, because the public paper/repo do not provide enough exact evaluation detail to uniquely reproduce the published Maze2D row. However, it is a strong negative result for the public-code implementation under a controlled shared-condition evaluation.

## Important Clarification

The saved `results/*.png` files are **planned trajectories**, not executed rollouts.

- Planned images are saved from the sampled plan before environment execution.
- Rollout safety metrics are computed from the actual executed trajectory in the environment.

So if a `results/*.png` image crosses maze walls, that means the **plan itself is off-manifold / geometrically implausible**. It does not mean the saved image is the rollout.

## Benchmark Setup

- Dataset: `maze2d-large-v1`
- Horizon / diffusion steps: `H384 / T256`
- Shared evaluation set: **100 safe start/goal pairs**, generated once and reused across methods
- Shared condition file:
  - [shared_100_seed42.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/eval_conditions/shared_100_seed42.json)
- Evaluation seed: `42`
- Device used for final runs: **GPU**

## What Was Implemented

To make the comparison fair and reproducible, I added a shared evaluator and method-specific entrypoints:

- [plan_eval_common.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_common.py)
- [plan_eval_cfm.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_cfm.py)
- [plan_eval_safe_cfm.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_safe_cfm.py)
- [plan_eval_safegd_v2.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_safegd_v2.py)
- [plan_eval_ablation.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_ablation.py)
- [plan_eval_cfm_plain.py](/mounted_volume/SafeFlowMatcher/scripts/plan_eval_cfm_plain.py)

The new `cfm_plain` entrypoint runs the repo's existing `cfm` checkpoint family with **`safety=false`**, i.e. plain flow matching without CBF.

## Method Definitions Used

- `CFM + CBF`: public-code `cfm` with test-time CBF enabled
- `CFM plain`: public-code `cfm` with no CBF
- `safe_cfm v1`: SGD-style safety training v1
- `safegd_cfm_v2`: trajectory-aware SafeGD v2, no test-time CBF
- `ablation_cfm`: normal FM trained after filtering unsafe data
- `ablation + safegd_cfm_v2`: SafeGD v2 trained on the filtered dataset from an ablation warm start

## SafeGD v1 vs v2: What Actually Changed

This is the main algorithmic difference behind my two SafeGD variants.

### `safe_cfm` v1

`safe_cfm` v1 keeps the original FM training objective, then adds a second safety gradient computed from a **CBF penalty on FM interpolation states**.

In code:

- config: [maze2d.py](/mounted_volume/SafeFlowMatcher/config/maze2d.py#L173)
- trainer branch: [training.py](/mounted_volume/SafeFlowMatcher/diffuser/utils/training.py#L228)
- safety loss: [cfm.py](/mounted_volume/SafeFlowMatcher/diffuser/models/cfm.py#L449)

Conceptually:

1. sample a training batch
2. compute standard FM loss
3. sample another batch
4. create FM interpolation states `x_t`
5. penalize CBF violation on those interpolation states
6. combine FM gradient and safety gradient with the SafeGD update

Pseudocode:

```text
g_fm   = grad( FM_loss(x, cond) )
g_safe = grad( CBF_penalty_on_interpolation_states(x_t) )
update = SafeGD(g_fm, g_safe)
step(update)
```

Important property of v1:

- the safety term is applied to **intermediate FM states**
- it does **not** directly train on the final generated trajectory used at planning time

This makes v1 easy to add, but it also makes it prone to a mismatch:

> it can learn to push interpolation states away from obstacles without learning to generate realistic, usable plans

That matches the observed behavior: very high planned BS values, but severe jumpy/trap-like failure and poor score.

### `safegd_cfm_v2`

`safegd_cfm_v2` changes the safety objective from "safe interpolation states" to "safe generated trajectories."

In code:

- config: [maze2d.py](/mounted_volume/SafeFlowMatcher/config/maze2d.py#L265)
- trainer branch: [training.py](/mounted_volume/SafeFlowMatcher/diffuser/utils/training.py#L264)
- trajectory safety loss: [cfm.py](/mounted_volume/SafeFlowMatcher/diffuser/models/cfm.py#L394)

Conceptually:

1. warm-start from a trained normal CFM checkpoint
2. compute standard FM loss
3. generate a short differentiable rollout using Euler steps
4. measure safety directly on that generated trajectory
5. penalize three things:
   - barrier violation
   - large local jumps ("trap")
   - trajectory roughness / lack of smoothness
6. combine FM gradient and safety gradient with SafeGD
7. cap the safe update with a trust region so safety does not dominate the FM gradient too aggressively

Pseudocode:

```text
g_fm = grad( FM_loss(x, cond) )

traj = differentiable_short_rollout(model, cond)
L_safe =
    w_barrier * barrier_violation(traj)
  + w_trap    * local_jump_penalty(traj)
  + w_smooth  * smoothness_penalty(traj)

g_safe = grad(L_safe)
update = SafeGD_with_trust_region(g_fm, g_safe)
step(update)
```

Important properties of v2:

- safety is evaluated on the **actual generated trajectory**
- it includes a **trap penalty**
- it includes a **smoothness penalty**
- it uses a **warm start** from the base CFM checkpoint
- it uses a **trust region** to avoid destroying the base planner

### Practical Summary

The easiest way to remember the difference is:

```text
v1 = "make FM interpolation states look safe"
v2 = "make the generated trajectory itself look safe and usable"
```

That is why the qualitative outcomes differ so much:

- `safe_cfm` v1 pushes hard on the barrier and often becomes unrealistic or trapped
- `safegd_cfm_v2` is much more stable and planner-like, but still does not achieve strong safety under the shared-condition benchmark

## Current Quantitative Results

### Shared-Condition GPU Evaluation

| Method | Planned Safe Rate | Rollout Safe Rate | Score | Trap |
|---|---:|---:|---:|---:|
| CFM plain | 41% | 34% | 1.3305 ± 0.5812 | 0/100 |
| CFM + CBF | 89% | 34% | 1.3288 ± 0.5804 | 1/100 |
| safe_cfm v1 | 89% | 41% | 0.3862 ± 0.4739 | 100/100 |
| safegd_cfm_v2 | 54% | 44% | 1.2917 ± 0.5630 | 0/100 |
| ablation_cfm | 78% | 68% | 0.9668 ± 0.7264 | 0/100 |
| ablation + safegd_cfm_v2 | 79% | 66% | 0.9718 ± 0.7197 | 0/100 |

### BS Metrics

| Method | Planned BS1 | Planned BS2 | Rollout BS1 | Rollout BS2 |
|---|---:|---:|---:|---:|
| CFM plain | 0.8384 ± 2.2404 | 33.3846 ± 67.0863 | 0.9715 ± 2.4023 | 42.2209 ± 85.1707 |
| CFM + CBF | 1.0276 ± 2.1400 | 33.6285 ± 67.3475 | 0.9938 ± 2.3929 | 42.3100 ± 85.2664 |
| safe_cfm v1 | 8.5095 ± 6.5577 | 209.8904 ± 298.7170 | 1.4033 ± 2.9752 | 49.6075 ± 58.6367 |
| safegd_cfm_v2 | 0.9993 ± 2.2660 | 34.3929 ± 68.4598 | 1.1169 ± 2.5129 | 42.8268 ± 88.2190 |
| ablation_cfm | 2.6318 ± 3.1095 | 62.9876 ± 92.8168 | 2.7451 ± 3.8332 | 78.6843 ± 138.2260 |
| ablation + safegd_cfm_v2 | 2.6364 ± 3.1743 | 63.9704 ± 94.8949 | 2.6868 ± 3.8702 | 80.6385 ± 142.9334 |

### CBF Correction Profile

I also measured how much inference-time CBF correction is needed by `CFM + CBF` versus `safegd_cfm_v2` when the same CBF filter is enabled for measurement.

- [cbf_correction_profile.png](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile.png)
- [cbf_correction_profile.csv](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile.csv)
- [cbf_correction_profile.json](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile.json)

This is not a new training result. It measures planner-side correction demand:

```text
|| corrected_position_step - raw_position_step ||_2
```

Average normalized correction magnitude:

| Method | Checkpoint | Mean Correction | Max Mean Correction |
|---|---:|---:|---:|
| CFM + CBF | 700000 | 0.000042 | 0.002782 |
| SafeGD v2 + CBF measurement | 180000 | 0.000033 | 0.002782 |

### Hard-Case CBF Correction Profile

I also ran the same correction-demand measurement on a fixed hard subset: the 20 shared trials with the lowest baseline `CFM + CBF` planned safety margin, where hardness is defined as:

```text
min(planned_BS1, planned_BS2)
```

- [cbf_correction_profile_hard20_log.png](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile_hard20_log.png)
- [cbf_correction_profile_hard20_log.csv](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile_hard20_log.csv)
- [cbf_correction_profile_hard20_log.json](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile_hard20_log.json)
- [cbf_correction_profile_hard20_log_indices.json](/mounted_volume/SafeFlowMatcher/reports/cbf_correction_profile_hard20_log_indices.json)

Average normalized correction magnitude on the hard subset:

| Method | Checkpoint | Mean Correction | Max Mean Correction |
|---|---:|---:|---:|
| CFM + CBF (hard 20) | 700000 | 0.000119 | 0.013909 |
| SafeGD v2 + CBF measurement (hard 20) | 180000 | 0.000103 | 0.013909 |

## Interpretation

### 1. Public-code SafeFlowMatcher does not show strong rollout safety here

The surprising result is that:

- `CFM plain` rollout safe rate = `34%`
- `CFM + CBF` rollout safe rate = `34%`

So on this shared-condition benchmark, test-time CBF does **not** improve rollout safety in a meaningful way.

### 2. `safe_cfm v1` shows the expected failure mode

`safe_cfm v1` gets very large planned BS values, but:

- score collapses
- trap rate is `100/100`
- planned trajectories often look distorted / unrealistic

This matches the qualitative suspicion that v1 over-optimizes barrier values at the expense of usable planning.

### 3. `safegd_cfm_v2` is the cleanest SafeGD variant so far

`safegd_cfm_v2`:

- keeps score reasonably high
- keeps trap rate at `0/100`
- improves rollout safe rate to `44%`

But it still does **not** achieve strong safety.

### 4. Ablation performs best on rollout safety in this benchmark

`ablation_cfm` currently has the highest rollout safe rate: `68%`.

It is still not fully safe, but it is the strongest method in this shared-condition benchmark by that metric.

## Relation To The Published SafeFlowMatcher Result

The public README / project page report the Maze2D SafeFlowMatcher row as:

- `BS1 = 0.010`
- `BS2 = 0.010`
- `Score = 1.632 ± 0.003`
- `Time = 4.71 ms`
- `Trap = 0%`

However, the public paper/repo do **not** provide enough exact evaluation detail to uniquely reproduce that row:

- no exact 100-condition list
- no exact start/goal protocol
- no clear statement of planned-vs-rollout BS for that table
- no exact timing recipe
- no clearly labeled original `cfm + CBF` release result folder

Therefore, my current result should be described as:

> a standardized reevaluation of the public-code implementation, not a guaranteed exact reproduction of the published Maze2D number.

## Important Saved Artifacts

### Shared condition file

- [shared_100_seed42.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/eval_conditions/shared_100_seed42.json)

### Plain CFM (no CBF)

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_plain_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_plain_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json)
- [safety_stats.png](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_plain_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/safety_stats.png)

### CFM + CBF (public-code SafeFlowMatcher reevaluation)

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json)
- [safety_stats.png](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/safety_stats.png)

### safe_cfm v1

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safe_cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safe_cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json)

### safegd_cfm_v2

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json)

### ablation_cfm

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/ablation_cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/ablation_cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json)

### ablation + safegd_cfm_v2

- [results](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_filtered_fullrun180k_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu_fullrun180k/results)
- [rollout.json](/mounted_volume/SafeFlowMatcher/logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_filtered_fullrun180k_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu_fullrun180k/rollout.json)

## Current Status

At this point I have:

1. a reproducible 100-condition benchmark
2. matched visual outputs for all methods
3. summary metrics for all methods
4. a plain-FM baseline added and evaluated

The main open research question is no longer "can I run the code?" but rather:

> why does the public-code SafeFlowMatcher implementation fail to improve rollout safety over plain FM under this benchmark?

## Recommended Paper Framing

If these results are used in a paper, the safest framing is:

> We reevaluate the authors' public implementation under a unified shared-condition rollout benchmark.

Avoid claiming:

> exact reproduction of the published SafeFlowMatcher Maze2D table.

That stronger claim is not supported by the public materials.
