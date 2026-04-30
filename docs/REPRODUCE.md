# Reproduce Notes

These commands assume the original SafeFlowMatcher checkout is available and that this artifact repo is beside it:

```text
/mounted_volume/SafeFlowMatcher
/mounted_volume/safegd-safeflowmatcher-evidence
```

## Shared 100-Condition Evaluations

Run from the original SafeFlowMatcher checkout:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plan_eval_cfm_plain.py --device cuda --prefix plans/eval_shared100_gpu/cfm_plain --suffix shared100_seed42_gpu
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plan_eval_cfm.py --device cuda --prefix plans/eval_shared100_gpu/cfm --suffix shared100_seed42_gpu
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plan_eval_safe_cfm.py --device cuda --prefix plans/eval_shared100_gpu/safe_cfm --suffix shared100_seed42_gpu
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plan_eval_safegd_v2.py --device cuda --prefix plans/eval_shared100_gpu/safegd_cfm_v2 --suffix shared100_seed42_gpu
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plan_eval_ablation.py --device cuda --prefix plans/eval_shared100_gpu/ablation_cfm --suffix shared100_seed42_gpu
```

The result folders are copied into this repo under `results/shared100_gpu/`.

## CBF Correction Profile

All 100 cases, log y-axis:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plot_cbf_correction_profile.py --device cuda --num_trials 100 --y_scale log --output_prefix reports/cbf_correction_profile_log
```

Hard 20 cases, log y-axis:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/plot_cbf_correction_profile.py --device cuda --num_trials 100 --subset_mode hard_cfm_min_bs --subset_size 20 --y_scale log --output_prefix reports/cbf_correction_profile_hard20_log
```

## Notes

- `results/*.png` inside each method folder are planned trajectories, not executed rollouts.
- `rollout.json` contains the aggregate planned and rollout metrics.
- The fixed start/goal set is `results/eval_conditions/shared_100_seed42.json`.
- The copied source files in `code/modified_source/` are snapshots, not a full standalone SafeFlowMatcher checkout.

