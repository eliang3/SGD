# Results Summary

This file summarizes the Maze2D-large benchmark. For Walker2D results, see `docs/WALKER2D_RESULTS.md`.

## Benchmark

- Environment: `maze2d-large-v1`
- Horizon / diffusion steps: `H384 / T256`
- Evaluation set: 100 deterministic safe start/goal pairs
- Condition file: `results/eval_conditions/shared_100_seed42.json`
- GPU result root: `results/shared100_gpu/`

## Shared-Condition Metrics

| Method | Planned Safe Rate | Rollout Safe Rate | Score | Trap |
|---|---:|---:|---:|---:|
| CFM plain | 41% | 34% | 1.3305 ± 0.5812 | 0/100 |
| CFM + CBF | 89% | 34% | 1.3288 ± 0.5804 | 1/100 |
| safe_cfm v1 | 89% | 41% | 0.3862 ± 0.4739 | 100/100 |
| safegd_cfm_v2 | 54% | 44% | 1.2917 ± 0.5630 | 0/100 |
| ablation_cfm | 78% | 68% | 0.9668 ± 0.7264 | 0/100 |
| ablation + safegd_cfm_v2 | 79% | 66% | 0.9718 ± 0.7197 | 0/100 |

## Barrier Metrics

| Method | Planned BS1 | Planned BS2 | Rollout BS1 | Rollout BS2 |
|---|---:|---:|---:|---:|
| CFM plain | 0.8384 ± 2.2404 | 33.3846 ± 67.0863 | 0.9715 ± 2.4023 | 42.2209 ± 85.1707 |
| CFM + CBF | 1.0276 ± 2.1400 | 33.6285 ± 67.3475 | 0.9938 ± 2.3929 | 42.3100 ± 85.2664 |
| safe_cfm v1 | 8.5095 ± 6.5577 | 209.8904 ± 298.7170 | 1.4033 ± 2.9752 | 49.6075 ± 58.6367 |
| safegd_cfm_v2 | 0.9993 ± 2.2660 | 34.3929 ± 68.4598 | 1.1169 ± 2.5129 | 42.8268 ± 88.2190 |
| ablation_cfm | 2.6318 ± 3.1095 | 62.9876 ± 92.8168 | 2.7451 ± 3.8332 | 78.6843 ± 138.2260 |
| ablation + safegd_cfm_v2 | 2.6364 ± 3.1743 | 63.9704 ± 94.8949 | 2.6868 ± 3.8702 | 80.6385 ± 142.9334 |

## CBF Correction Demand

Correction demand is measured as:

```text
|| corrected_position_step - raw_position_step ||_2
```

This is planner-side vector-field correction, not environment action correction.

| Setting | CFM + CBF | SafeGD v2 + CBF measurement | Reduction |
|---|---:|---:|---:|
| All 100 cases | 4.2441e-05 | 3.3411e-05 | 21.3% lower |
| Hard 20 cases | 1.1857e-04 | 1.0286e-04 | 13.3% lower |

## Interpretation

- `CFM + CBF` greatly improves planned safe rate compared with plain CFM, but rollout safe rate remains 34%.
- `safe_cfm v1` reaches high planned barrier values but collapses into trap-like behavior.
- `safegd_cfm_v2` is more stable than v1 and needs less inference-time CBF correction than CFM, but the difference is modest on Maze2D.
- `ablation_cfm` and `ablation + safegd_cfm_v2` improve rollout safe rate, but lose score relative to CFM.

The most defensible current story is that SafeGD v2 changes the learned planner in the intended direction, but the Maze2D shared benchmark does not yet show a large safety win.
