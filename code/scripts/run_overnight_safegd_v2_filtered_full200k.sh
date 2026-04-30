#!/usr/bin/env bash
set -euo pipefail

cd /mounted_volume/SafeFlowMatcher

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH=/mounted_volume/SafeFlowMatcher
export MPLCONFIGDIR=/tmp/mpl
export D4RL_SUPPRESS_IMPORT_ERROR=1
export MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210
export LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}

TRAIN_PREFIX="safegd_cfm_v2_filtered_full200k/"
TRAIN_LOADPATH="safegd_cfm_v2_filtered_full200k/H384_T256"
TRAIN_DIR="logs/maze2d-large-v1/${TRAIN_LOADPATH}"

EVAL_PREFIX="plans/eval_shared100_gpu/safegd_cfm_v2_filtered_full200k"
EVAL_SUFFIX="shared100_seed42_gpu_full200k"
EVAL_DIR="logs/maze2d-large-v1/${EVAL_PREFIX}_H384_T256_LimitsNormalizer_b1_condFalse/${EVAL_SUFFIX}"

OVERNIGHT_DIR="logs/maze2d-large-v1/overnight"
STATUS_FILE="${OVERNIGHT_DIR}/safegd_v2_filtered_full200k.status"
SUMMARY_FILE="reports/safegd_v2_filtered_full200k_summary.md"

mkdir -p "${OVERNIGHT_DIR}"
mkdir -p reports

{
  echo "[start] $(date -Iseconds)"
  echo "gpu=${CUDA_VISIBLE_DEVICES}"
  echo "train_dir=${TRAIN_DIR}"
  echo "eval_dir=${EVAL_DIR}"
} > "${STATUS_FILE}"

echo "[runner] starting full training at $(date -Iseconds)"
.venv/bin/python -u scripts/train_safegd_v2_filtered.py \
  --device cuda \
  --prefix "${TRAIN_PREFIX}"

echo "[runner] training finished at $(date -Iseconds)" | tee -a "${STATUS_FILE}"

echo "[runner] starting shared-100 evaluation at $(date -Iseconds)"
.venv/bin/python -u scripts/plan_eval_safegd_v2_filtered.py \
  --device cuda \
  --prefix "${EVAL_PREFIX}" \
  --suffix "${EVAL_SUFFIX}" \
  --diffusion_epoch 200000 \
  --diffusion_loadpath "${TRAIN_LOADPATH}"

echo "[runner] evaluation finished at $(date -Iseconds)" | tee -a "${STATUS_FILE}"

python3 - <<'PY'
import json
from pathlib import Path

base = Path('/mounted_volume/SafeFlowMatcher')
paths = {
    'safegd_v2': base / 'logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json',
    'ablation': base / 'logs/maze2d-large-v1/plans/eval_shared100_gpu/ablation_cfm_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu/rollout.json',
    'filtered_safegd_v2_full200k': base / 'logs/maze2d-large-v1/plans/eval_shared100_gpu/safegd_cfm_v2_filtered_H384_T256_LimitsNormalizer_b1_condFalse/shared100_seed42_gpu_full200k/rollout.json',
}

rows = {}
for key, path in paths.items():
    with open(path) as f:
        rows[key] = json.load(f)

def fmt_mean_std(stats):
    return f"{stats['mean']:.4f} ± {stats['std']:.4f}"

def fmt_safe(stats):
    return f"{stats['safe_total_rate']*100:.0f}%"

def fmt_trap(val):
    return val

summary = [
    '# SafeGD v2 Filtered Full-Run Summary',
    '',
    'This file was generated automatically after the overnight full 200k training run and shared-100 evaluation.',
    '',
    '| Method | Planned Safe Rate | Rollout Safe Rate | Score | Trap |',
    '|---|---:|---:|---:|---:|',
]

labels = {
    'safegd_v2': 'safegd_v2',
    'ablation': 'ablation',
    'filtered_safegd_v2_full200k': 'filtered + safegd_v2 (full200k)',
}

for key in ('safegd_v2', 'ablation', 'filtered_safegd_v2_full200k'):
    row = rows[key]
    summary.append(
        f"| {labels[key]} | "
        f"{fmt_safe(row['planned_safety_stats'])} | "
        f"{fmt_safe(row['rollout_safety_stats'])} | "
        f"{fmt_mean_std(row['score_stats'])} | "
        f"{fmt_trap(row['local_trap1'])} |"
    )

summary.append('')
summary.append('## Paths')
summary.append('')
for key, path in paths.items():
    summary.append(f"- {labels[key]}: `{path}`")

output_path = base / 'reports/safegd_v2_filtered_full200k_summary.md'
output_path.write_text('\n'.join(summary) + '\n')
PY

echo "[done] $(date -Iseconds)" | tee -a "${STATUS_FILE}"
