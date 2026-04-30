# SafeGD / SafeFlowMatcher Evidence Repo

This repository is a documented artifact bundle for the Maze2D-large SafeFlowMatcher / SafeGD comparison.

It contains:

- shared-condition evaluation code
- snapshots of the modified source files needed for the experiments
- the fixed 100 start/goal condition file
- full shared GPU evaluation outputs
- correction-demand plots and CSV/JSON summaries
- a mentor-facing report describing the current status

The main question this repo supports is:

> Under the same 100 Maze2D start/goal pairs, how do plain CFM, CFM + inference-time CBF, SafeGD variants, and ablations differ visually and quantitatively?

## Key Files

- `docs/RESULTS_SUMMARY.md`: concise result table and interpretation.
- `docs/REPRODUCE.md`: commands and paths for reproducing the shared evaluations.
- `results/reports/maze2d_shared_eval_report.md`: full working report.
- `results/eval_conditions/shared_100_seed42.json`: fixed shared start/goal set.
- `results/shared100_gpu/`: full shared-condition GPU outputs.
- `code/scripts/`: evaluation, plotting, and training entrypoints added for this work.
- `code/modified_source/`: snapshots of modified source files.
- `code/source_changes.patch`: patch against the working SafeFlowMatcher checkout at artifact time.

## Main Result Snapshot

The shared-condition GPU benchmark uses the same 100 start/goal pairs for all methods.

| Method | Planned Safe Rate | Rollout Safe Rate | Score | Trap |
|---|---:|---:|---:|---:|
| CFM plain | 41% | 34% | 1.3305 ± 0.5812 | 0/100 |
| CFM + CBF | 89% | 34% | 1.3288 ± 0.5804 | 1/100 |
| safe_cfm v1 | 89% | 41% | 0.3862 ± 0.4739 | 100/100 |
| safegd_cfm_v2 | 54% | 44% | 1.2917 ± 0.5630 | 0/100 |
| ablation_cfm | 78% | 68% | 0.9668 ± 0.7264 | 0/100 |
| ablation + safegd_cfm_v2 | 79% | 66% | 0.9718 ± 0.7197 | 0/100 |

## Correction-Demand Result

The CBF correction profile measures how much inference-time CBF changes the planned vector field step.

Average normalized correction magnitude:

| Setting | CFM + CBF | SafeGD v2 + CBF measurement | Reduction |
|---|---:|---:|---:|
| All 100 cases | 4.2441e-05 | 3.3411e-05 | 21.3% lower |
| Hard 20 cases | 1.1857e-04 | 1.0286e-04 | 13.3% lower |

The plot files are:

- `results/reports/cbf_correction_profile_log.png`
- `results/reports/cbf_correction_profile_hard20_log.png`

## Important Caveat

This artifact documents the behavior of the public-code-style implementation under our fixed shared-condition benchmark. It does not prove the published SafeFlowMatcher result is wrong, because the paper/repo do not provide enough exact evaluation details to uniquely reproduce the headline Maze2D number.

The strongest claim supported here is:

> Under this shared-condition benchmark, CFM + test-time CBF does not improve rollout safety over plain CFM, while SafeGD v2 modestly reduces inference-time CBF correction demand.

