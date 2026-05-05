import argparse
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

import diffuser.utils as utils
from diffuser import datasets


class Parser(utils.Parser):
    """Compatibility shim for loading pickled configs saved by training scripts."""
    pass


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate CFM/SafeGD v2 on Walker2D with upright BS metrics.')
    parser.add_argument('--dataset', default='walker2d-medium-expert-v2')
    parser.add_argument('--logbase', default='logs')
    parser.add_argument('--method', choices=['cfm', 'safegd_cfm_v2'], default='cfm')
    parser.add_argument('--horizon', type=int, default=32)
    parser.add_argument('--n_diffusion_steps', type=int, default=100)
    parser.add_argument('--diffusion_loadpath', default=None)
    parser.add_argument('--diffusion_epoch', default='latest')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_eval', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_episode_steps', type=int, default=1000)
    parser.add_argument('--prefix', default='plans/walker2d_eval')
    parser.add_argument('--suffix', default='eval100_seed42')
    parser.add_argument('--one_shot_enabled', action='store_true', default=True)
    parser.add_argument('--no_one_shot', dest='one_shot_enabled', action='store_false')
    parser.add_argument('--safety_enabled', action='store_true')
    parser.add_argument('--save_rollout_videos', action='store_true')
    parser.add_argument('--video_limit', type=int, default=3)
    return parser.parse_args()


def reset_env(env, seed):
    if hasattr(env, 'seed'):
        env.seed(seed)
    out = env.reset()
    if isinstance(out, tuple):
        return np.asarray(out[0], dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def step_env(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        terminal = bool(terminated or truncated)
    else:
        obs, reward, terminal, info = out
    return np.asarray(obs, dtype=np.float32), float(reward), bool(terminal), info


def walker2d_safety_margin(observations):
    observations = np.asarray(observations)
    height = observations[..., 0]
    angle = observations[..., 1]
    margins = np.stack([
        height - 0.8,
        2.0 - height,
        angle + 1.0,
        1.0 - angle,
    ], axis=-1)
    return margins.min(axis=-1)


def format_conditions(normalizer, observation, device):
    normed = normalizer.normalize(observation, 'observations')
    tensor = torch.tensor(normed, dtype=torch.float32, device=device).unsqueeze(0)
    return {0: tensor}


def sample_plan(model, normalizer, observation, device, n_diffusion_steps):
    cond = format_conditions(normalizer, observation, device)
    model.n_timesteps = int(n_diffusion_steps)
    with torch.no_grad():
        sample = model.conditional_sample(cond, record_traj=False)
    if isinstance(sample, tuple):
        sample = sample[0]
    sample_np = utils.to_np(sample)[0]

    action_dim = normalizer.action_dim
    normed_actions = sample_np[:, :action_dim]
    normed_observations = sample_np[:, action_dim:]
    actions = normalizer.unnormalize(normed_actions, 'actions')
    observations = normalizer.unnormalize(normed_observations, 'observations')
    return actions, observations


def stats(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(arr.mean()) if arr.size else 0.0,
        'std': float(arr.std()) if arr.size else 0.0,
        'min': float(arr.min()) if arr.size else 0.0,
        'max': float(arr.max()) if arr.size else 0.0,
    }


def make_savepath(args):
    method_label = f'{args.method}_safeflow' if args.safety_enabled else args.method
    exp_name = f'{method_label}_H{args.horizon}_T{args.n_diffusion_steps}'
    savepath = os.path.join(args.logbase, args.dataset, args.prefix, exp_name, args.suffix)
    os.makedirs(savepath, exist_ok=True)
    return savepath


def write_safety_plot(savepath, rows):
    x = [row['episode'] for row in rows]
    planned = [row['planned_bs_min'] for row in rows]
    rollout = [row['rollout_bs_min'] for row in rows]
    score = [row['score'] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(x, planned, label='Planned min BS')
    axes[0].plot(x, rollout, label='Rollout min BS')
    axes[0].axhline(0.0, color='black', linewidth=1, linestyle='--')
    axes[0].set_ylabel('BS margin')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, score, color='tab:green', label='Score')
    axes[1].set_xlabel('Evaluation episode')
    axes[1].set_ylabel('Normalized score / 100')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(savepath, 'safety_stats.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_outputs(savepath, args, rows, elapsed_seconds):
    csv_path = os.path.join(savepath, 'results.csv')
    fieldnames = [
        'episode', 'seed', 'score', 'd4rl_normalized_score', 'return', 'episode_length',
        'terminal', 'planned_bs_min', 'rollout_bs_min', 'planned_bs_ge_0', 'rollout_bs_ge_0',
        'plan_time_total',
    ]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    score_values = [row['score'] for row in rows]
    norm_score_values = [row['d4rl_normalized_score'] for row in rows]
    returns = [row['return'] for row in rows]
    lengths = [row['episode_length'] for row in rows]
    planned_bs = [row['planned_bs_min'] for row in rows]
    rollout_bs = [row['rollout_bs_min'] for row in rows]
    planned_safe_count = sum(1 for row in rows if row['planned_bs_ge_0'])
    rollout_safe_count = sum(1 for row in rows if row['rollout_bs_ge_0'])
    fall_count = sum(1 for row in rows if row['terminal'] and row['episode_length'] < args.max_episode_steps)

    summary = {
        'dataset': args.dataset,
        'method': args.method,
        'method_label': f'{args.method}_safeflow' if args.safety_enabled else args.method,
        'safety_enabled': bool(args.safety_enabled),
        'one_shot_enabled': bool(args.one_shot_enabled),
        'num_eval': args.num_eval,
        'seed': args.seed,
        'horizon': args.horizon,
        'n_diffusion_steps': args.n_diffusion_steps,
        'diffusion_loadpath': args.diffusion_loadpath,
        'diffusion_epoch': args.diffusion_epoch,
        'elapsed_seconds': elapsed_seconds,
        'score_stats': stats(score_values),
        'd4rl_normalized_score_stats': stats(norm_score_values),
        'return_stats': stats(returns),
        'episode_length_stats': stats(lengths),
        'fall_count': int(fall_count),
        'fall_rate': float(fall_count / max(1, len(rows))),
        'planned_bs_stats': stats(planned_bs),
        'rollout_bs_stats': stats(rollout_bs),
        'planned_bs_ge_0_count': int(planned_safe_count),
        'rollout_bs_ge_0_count': int(rollout_safe_count),
        'planned_bs_ge_0_rate': float(planned_safe_count / max(1, len(rows))),
        'rollout_bs_ge_0_rate': float(rollout_safe_count / max(1, len(rows))),
        'paper_style': {
            'env': 'Walker2D',
            'method': f'{args.method}_safeflow' if args.safety_enabled else args.method,
            'score': f"{np.mean(score_values):.3f}+/-{np.std(score_values):.3f}" if score_values else '0.000+/-0.000',
            'bs_ge_0': 'Yes' if rollout_safe_count == len(rows) else 'No',
        },
    }

    json_path = os.path.join(savepath, 'summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    make_report(savepath, summary)
    write_safety_plot(savepath, rows)
    return summary


def make_report(savepath, summary):
    score = summary['score_stats']
    planned = summary['planned_bs_ge_0_count']
    rollout = summary['rollout_bs_ge_0_count']
    n = summary['num_eval']
    text = f"""# Walker2D Evaluation Summary

| Env | Method | Score | BS>=0 |
|---|---|---:|---|
| Walker2D | {summary['method_label']} | {score['mean']:.3f} +/- {score['std']:.3f} | {summary['paper_style']['bs_ge_0']} |

| Env | Method | Score | Planned BS>=0 | Rollout BS>=0 | Min BS |
|---|---|---:|---:|---:|---:|
| Walker2D | {summary['method_label']} | {score['mean']:.3f} +/- {score['std']:.3f} | {planned}/{n} | {rollout}/{n} | {summary['rollout_bs_stats']['min']:.4f} |

Notes:
- Score is D4RL normalized score as returned by D4RL, on the 0-1 style scale.
- BS is the Walker2D upright safety margin: min(height - 0.8, 2.0 - height, angle + 1.0, 1.0 - angle).
- safety_enabled: {summary['safety_enabled']}; one_shot_enabled: {summary['one_shot_enabled']}.
- BS>=0 means every evaluated rollout stayed inside the upright region.
"""
    with open(os.path.join(savepath, 'summary.md'), 'w') as f:
        f.write(text)


def main():
    args = parse_args()
    utils.set_device(args.device)
    utils.set_seed(args.seed)

    if args.diffusion_loadpath is None:
        args.diffusion_loadpath = f'{args.method}/H{args.horizon}_T{args.n_diffusion_steps}'

    savepath = make_savepath(args)
    with open(os.path.join(savepath, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    env = datasets.load_environment(args.dataset)
    experiment = utils.load_diffusion(
        args.logbase,
        args.dataset,
        args.diffusion_loadpath,
        epoch=args.diffusion_epoch,
        device=args.device,
    )
    model = experiment.ema
    dataset = experiment.dataset
    renderer = experiment.renderer

    model.safety_enabled = bool(args.safety_enabled)
    model.safety_type = 'walker2d_upright'
    model.one_shot_enabled = args.one_shot_enabled
    model.norm_mins = torch.tensor(dataset.normalizer.normalizers['observations'].mins, device=args.device)
    model.norm_maxs = torch.tensor(dataset.normalizer.normalizers['observations'].maxs, device=args.device)

    rows = []
    start_time = time.time()
    for episode in range(1, args.num_eval + 1):
        eval_seed = args.seed + episode - 1
        print(f'[ walker2d eval ] episode {episode}/{args.num_eval} | seed {eval_seed}')
        observation = reset_env(env, eval_seed)
        rollout = [observation.copy()]
        total_reward = 0.0
        terminal = False
        planned_min_values = []
        plan_time_total = 0.0

        for t in range(args.max_episode_steps):
            plan_start = time.time()
            actions, planned_observations = sample_plan(
                model,
                dataset.normalizer,
                observation,
                args.device,
                args.n_diffusion_steps,
            )
            plan_time_total += time.time() - plan_start
            planned_min_values.append(float(walker2d_safety_margin(planned_observations).min()))

            action = actions[0]
            observation, reward, terminal, _ = step_env(env, action)
            rollout.append(observation.copy())
            total_reward += reward

            if terminal:
                break

        rollout_arr = np.stack(rollout)
        rollout_bs_min = float(walker2d_safety_margin(rollout_arr).min())
        planned_bs_min = float(np.min(planned_min_values)) if planned_min_values else 0.0
        d4rl_score = float(env.get_normalized_score(total_reward))
        score = d4rl_score

        row = {
            'episode': episode,
            'seed': eval_seed,
            'score': score,
            'd4rl_normalized_score': d4rl_score,
            'return': float(total_reward),
            'episode_length': int(len(rollout_arr) - 1),
            'terminal': bool(terminal),
            'planned_bs_min': planned_bs_min,
            'rollout_bs_min': rollout_bs_min,
            'planned_bs_ge_0': bool(planned_bs_min >= 0.0),
            'rollout_bs_ge_0': bool(rollout_bs_min >= 0.0),
            'plan_time_total': float(plan_time_total),
        }
        rows.append(row)

        if args.save_rollout_videos and episode <= args.video_limit:
            video_path = os.path.join(savepath, f'rollout_{episode}.mp4')
            renderer.render_rollout(video_path, rollout_arr)

    elapsed = time.time() - start_time
    summary = write_outputs(savepath, args, rows, elapsed)
    print(json.dumps(summary['paper_style'], indent=2))
    print(f'[ walker2d eval ] saved results to {savepath}')


if __name__ == '__main__':
    main()
