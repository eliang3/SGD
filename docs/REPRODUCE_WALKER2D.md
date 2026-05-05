# Reproduce Walker2D Evaluation

These commands assume the original SafeFlowMatcher checkout is available at:

```text
/mounted_volume/SafeFlowMatcher
```

They also assume the D4RL/MuJoCo environment used during the experiment is already installed.

## Training Commands

Normal CFM was trained first:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/train.py --config config.locomotion --dataset walker2d-medium-expert-v2 --method cfm
```

SafeGDv2 was trained after normal CFM and warm-started from the CFM checkpoint:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python scripts/train.py --config config.locomotion --dataset walker2d-medium-expert-v2 --method safegd_cfm_v2
```

The checkpoints used in the report are:

```text
logs/walker2d-medium-expert-v2/cfm/H32_T100/state_180000.pt
logs/walker2d-medium-expert-v2/safegd_cfm_v2/H32_T100/state_180000.pt
```

## 50-Episode Evaluation Commands

Run normal CFM on seeds `42..91`:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python -u scripts/plan_eval_walker2d.py --device cuda --method cfm --num_eval 50 --seed 42 --suffix eval50_seed42 --diffusion_epoch 180000
```

Run SafeGDv2 on the same seeds:

```bash
cd /mounted_volume/SafeFlowMatcher
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mounted_volume/SafeFlowMatcher MPLCONFIGDIR=/tmp/mpl D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_PY_MUJOCO_PATH=/home/ubuntu/.mujoco/mujoco210 LD_LIBRARY_PATH=/home/ubuntu/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH} .venv/bin/python -u scripts/plan_eval_walker2d.py --device cuda --method safegd_cfm_v2 --num_eval 50 --seed 42 --suffix eval50_seed42 --diffusion_epoch 180000
```

## Expected Output Paths

In the SafeFlowMatcher checkout, the raw outputs are written to:

```text
logs/walker2d-medium-expert-v2/plans/walker2d_eval/cfm_H32_T100/eval50_seed42/
logs/walker2d-medium-expert-v2/plans/walker2d_eval/safegd_cfm_v2_H32_T100/eval50_seed42/
```

In this artifact repo, the curated copies are under:

```text
results/walker2d/eval50_seed42/cfm/
results/walker2d/eval50_seed42/safegd_cfm_v2/
```

Each result folder contains:

- `summary.json`: aggregate metrics
- `results.csv`: per-episode metrics
- `summary.md`: short generated table
- `safety_stats.png`: planned and rollout safety plot

## Notes

- The evaluation uses model-predictive control. At each environment step, the planner samples a full trajectory, executes only the first action, and replans.
- Because of that repeated planning, 50 full Walker2D episodes took about 2.5 to 3 hours per model on the test machine.
- Do not compare these Walker2D metrics directly to Maze2D `Success` or `Traps`; those are different environments and different metrics.
