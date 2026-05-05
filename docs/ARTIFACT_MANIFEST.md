# Artifact Manifest

## Code

- `code/scripts/plan_eval_common.py`: shared 100-condition evaluator.
- `code/scripts/plan_eval_*.py`: method-specific evaluation entrypoints.
- `code/scripts/plot_cbf_correction_profile.py`: CBF correction-demand profiler.
- `code/scripts/train_safegd_v2_filtered.py`: filtered-data plus SafeGD v2 training entrypoint.
- `code/scripts/run_overnight_safegd_v2_filtered_full200k.sh`: full filtered SafeGD v2 train/eval run script.
- `code/modified_source/`: snapshots of modified SafeFlowMatcher source files.
- `code/source_changes.patch`: patch for modified tracked files in the working checkout.
- `code/walker2d/scripts/plan_eval_walker2d.py`: Walker2D evaluation entrypoint.
- `code/walker2d/modified_source/`: Walker2D-related source snapshots.
- `code/walker2d/source_changes_walker2d.patch`: Walker2D source patch from the working checkout.

## Results

- `results/eval_conditions/shared_100_seed42.json`: fixed 100 start/goal pairs.
- `results/shared100_gpu/`: complete shared-condition evaluation outputs, including per-method `results.csv`, `rollout.json`, `safety_stats.png`, and per-trial planned trajectory PNGs.
- `results/walker2d/eval50_seed42/`: Walker2D 50-episode CFM and SafeGDv2 outputs.
- `results/reports/maze2d_shared_eval_report.md`: full status report.
- `results/reports/cbf_correction_profile_log.*`: all-100 correction-demand data and plot.
- `results/reports/cbf_correction_profile_hard20_log.*`: hard-20 correction-demand data and plot.
- `results/reports/shared_eval_trial_36_annotated.png`: annotated comparison example.
- `results/reports/plain_cbf_v2_trial_41.png`: visual example comparing plain CFM, CFM + CBF, and SafeGD v2.

## Docs

- `docs/WALKER2D_RESULTS.md`: mentor-facing Walker2D result report.
- `docs/REPRODUCE_WALKER2D.md`: Walker2D training and evaluation commands.
