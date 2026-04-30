import argparse
import copy
import csv
import importlib
import json
import math
import os
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffuser.guides.policies import Policy
import diffuser.datasets as datasets
import diffuser.utils as utils

from plan_eval_common import SharedEvalParser, load_or_create_shared_conditions, set_global_seed


class Parser(SharedEvalParser):
    """Compatibility shim for loading pickled configs saved by older scripts."""
    pass


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot CBF correction magnitude profiles for shared Maze2D conditions.'
    )
    parser.add_argument('--dataset', default='maze2d-large-v1')
    parser.add_argument('--config', default='config.maze2d')
    parser.add_argument('--logbase', default='logs')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_trials', type=int, default=100)
    parser.add_argument('--eval_seed', type=int, default=42)
    parser.add_argument('--shared_condition_count', type=int, default=100)
    parser.add_argument('--shared_conditions_path', default=None)
    parser.add_argument('--max_resample_attempts', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--cfm_epoch', default='700000')
    parser.add_argument('--safegd_epoch', default='180000')
    parser.add_argument('--output_prefix', default='reports/cbf_correction_profile')
    parser.add_argument('--subset_mode', default='all', choices=['all', 'hard_cfm_min_bs'])
    parser.add_argument('--subset_size', type=int, default=20)
    parser.add_argument('--y_scale', default='linear', choices=['linear', 'log'])
    return parser.parse_args()


def dataset_key(dataset):
    return dataset.replace('-', '_')


def merged_plan_config(config_name, dataset, method='cfm'):
    module = importlib.import_module(config_name)
    params = copy.deepcopy(getattr(module, method)['plan'])
    key = dataset_key(dataset)
    if hasattr(module, key) and 'plan' in getattr(module, key):
        params.update(copy.deepcopy(getattr(module, key)['plan']))
    return params


def build_method_args(cli_args, method, loadpath, epoch):
    params = merged_plan_config(cli_args.config, cli_args.dataset, method='cfm')
    params.update({
        'dataset': cli_args.dataset,
        'config': cli_args.config,
        'method': method,
        'logbase': cli_args.logbase,
        'device': cli_args.device,
        'batch_size': cli_args.batch_size,
        'eval_seed': cli_args.eval_seed,
        'num_trials': cli_args.num_trials,
        'use_shared_conditions': True,
        'shared_condition_count': cli_args.shared_condition_count,
        'shared_conditions_path': cli_args.shared_conditions_path,
        'max_resample_attempts': cli_args.max_resample_attempts,
        'diffusion_loadpath': loadpath,
        'diffusion_epoch': int(epoch) if str(epoch).isdigit() else epoch,
        'safety_enabled': True,
        'safety': 'true',
    })
    return SimpleNamespace(**params)


def load_policy(args):
    experiment = utils.load_diffusion(
        args.logbase,
        args.dataset,
        args.diffusion_loadpath,
        epoch=args.diffusion_epoch,
        device=args.device,
    )
    return experiment, Policy(experiment.ema, experiment.dataset.normalizer, args)


def run_profile(label, args, shared_conditions, selected_trial_indices=None, collect_trial_metadata=False):
    print(f'[ correction-profile ] Loading {label}')
    experiment, policy = load_policy(args)
    horizon = policy.diffusion_model.horizon
    policy.diffusion_model.record_cbf_corrections = True

    trial_profiles = []
    trial_metadata = []
    if selected_trial_indices is None:
        selected_trial_indices = list(range(args.num_trials))
    total_selected = len(selected_trial_indices)

    for selected_idx, trial_index in enumerate(selected_trial_indices, start=1):
        trial = shared_conditions[trial_index]
        human_trial_idx = trial_index + 1
        if selected_idx == 1 or selected_idx % 10 == 0 or selected_idx == total_selected:
            print(f'[ correction-profile ] {label}: {selected_idx}/{total_selected} (trial {human_trial_idx})')

        set_global_seed(args.eval_seed + trial_index)
        observation = np.asarray(trial['start_observation'], dtype=np.float32)
        goal = np.asarray(trial['goal'], dtype=np.float32)
        cond = {
            0: observation,
            horizon - 1: np.array([*goal, 0, 0], dtype=np.float32),
        }

        _, _, _, planned_safe1, planned_safe2, _, _, _, _, _ = policy(cond, batch_size=args.batch_size)
        correction = getattr(policy.diffusion_model, 'last_cbf_correction_magnitudes', None)
        if correction is None:
            raise RuntimeError(f'{label} did not record CBF correction magnitudes')

        correction = correction.float()
        reduce_dims = tuple(range(correction.ndim - 1))
        profile = correction.mean(dim=reduce_dims).numpy()
        if profile.shape[0] != horizon:
            raise RuntimeError(f'{label} profile length {profile.shape[0]} != horizon {horizon}')
        trial_profiles.append(profile)
        if collect_trial_metadata:
            trial_metadata.append({
                'trial_index_1based': human_trial_idx,
                'planned_safe1': float(planned_safe1),
                'planned_safe2': float(planned_safe2),
                'hardness_score': float(min(planned_safe1, planned_safe2)),
            })

    profiles = np.stack(trial_profiles, axis=0)
    mean = profiles.mean(axis=0)
    std = profiles.std(axis=0)
    sem = std / math.sqrt(profiles.shape[0])

    del policy
    del experiment
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'label': label,
        'method': args.method,
        'epoch': args.diffusion_epoch,
        'loadpath': args.diffusion_loadpath,
        'num_trials': args.num_trials,
        'horizon': int(horizon),
        'selected_trial_indices_1based': [index + 1 for index in selected_trial_indices],
        'mean': mean,
        'std': std,
        'sem': sem,
        'overall_mean': float(mean.mean()),
        'overall_max': float(mean.max()),
        'trial_metadata': trial_metadata if collect_trial_metadata else None,
    }


def save_csv(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    horizon = results[0]['horizon']
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'waypoint',
            'cfm_cbf_mean',
            'cfm_cbf_sem',
            'safegd_v2_cbf_measurement_mean',
            'safegd_v2_cbf_measurement_sem',
        ])
        for waypoint in range(horizon):
            writer.writerow([
                waypoint,
                results[0]['mean'][waypoint],
                results[0]['sem'][waypoint],
                results[1]['mean'][waypoint],
                results[1]['sem'][waypoint],
            ])


def save_json(path, cli_args, results, subset_info=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'dataset': cli_args.dataset,
        'eval_seed': cli_args.eval_seed,
        'shared_condition_count': cli_args.shared_condition_count,
        'num_trials': cli_args.num_trials,
        'subset_mode': cli_args.subset_mode,
        'subset_size': cli_args.subset_size,
        'y_scale': cli_args.y_scale,
        'metric': 'normalized_position_step_l2_cbf_correction',
        'definition': '||((x_corr - x_now) - (x_next_naive - x_now))[..., 2:4]||_2',
        'subset_info': subset_info,
        'curves': [
            {
                'label': result['label'],
                'method': result['method'],
                'epoch': result['epoch'],
                'loadpath': result['loadpath'],
                'horizon': result['horizon'],
                'selected_trial_indices_1based': result['selected_trial_indices_1based'],
                'overall_mean': result['overall_mean'],
                'overall_max': result['overall_max'],
                'mean': result['mean'].tolist(),
                'std': result['std'].tolist(),
                'sem': result['sem'].tolist(),
            }
            for result in results
        ],
    }
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)


def save_plot(path, results, y_scale='linear'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.arange(results[0]['horizon'])
    colors = ['#2f6fed', '#d14f2a']

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    for result, color in zip(results, colors):
        ax.plot(x, result['mean'], label=result['label'], color=color, linewidth=2.0)
        ax.fill_between(
            x,
            result['mean'] - result['sem'],
            result['mean'] + result['sem'],
            color=color,
            alpha=0.18,
            linewidth=0,
        )

    if y_scale == 'log':
        ax.set_yscale('log')
    ax.set_xlabel('Planned trajectory waypoint')
    ax.set_ylabel('Average CBF correction magnitude')
    ax.set_title('Inference-Time CBF Correction Demand')
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def select_hard_trials(cli_args, baseline_result):
    if baseline_result['trial_metadata'] is None:
        raise RuntimeError('Baseline result is missing per-trial metadata for hard-case selection')

    sorted_trials = sorted(
        baseline_result['trial_metadata'],
        key=lambda item: (item['hardness_score'], item['trial_index_1based']),
    )
    subset_size = min(cli_args.subset_size, len(sorted_trials))
    selected = sorted_trials[:subset_size]
    selected_zero_based = [item['trial_index_1based'] - 1 for item in selected]
    subset_info = {
        'rule': 'lowest_cfm_min_planned_bs',
        'subset_size': subset_size,
        'selected_trials': selected,
    }
    return selected_zero_based, subset_info


def save_subset_indices(path, subset_info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as handle:
        json.dump(subset_info, handle, indent=2)


def main():
    cli_args = parse_args()
    set_global_seed(cli_args.eval_seed)
    utils.set_device(cli_args.device)

    base_plan = merged_plan_config(cli_args.config, cli_args.dataset, method='cfm')
    horizon = base_plan['horizon']
    n_steps = base_plan['n_diffusion_steps']

    cfm_args = build_method_args(
        cli_args,
        method='cfm',
        loadpath=f'cfm/H{horizon}_T{n_steps}',
        epoch=cli_args.cfm_epoch,
    )
    safegd_args = build_method_args(
        cli_args,
        method='safegd_cfm_v2',
        loadpath=f'safegd_cfm_v2/H{horizon}_T{n_steps}',
        epoch=cli_args.safegd_epoch,
    )

    print('[ correction-profile ] Loading shared conditions')
    env = datasets.load_environment(cli_args.dataset)
    cfm_experiment, _ = load_policy(cfm_args)
    _, shared_conditions = load_or_create_shared_conditions(cfm_args, env, cfm_experiment.dataset)
    del cfm_experiment
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if cli_args.num_trials > len(shared_conditions):
        raise ValueError(f'num_trials={cli_args.num_trials} exceeds shared conditions={len(shared_conditions)}')

    baseline_result = run_profile(
        'CFM + CBF',
        cfm_args,
        shared_conditions,
        collect_trial_metadata=(cli_args.subset_mode == 'hard_cfm_min_bs'),
    )

    subset_info = None
    selected_trial_indices = None
    cfm_label = 'CFM + CBF'
    safegd_label = 'SafeGD v2 + CBF measurement'
    output_prefix = cli_args.output_prefix

    if cli_args.subset_mode == 'hard_cfm_min_bs':
        selected_trial_indices, subset_info = select_hard_trials(cli_args, baseline_result)
        hard_size = subset_info['subset_size']
        cfm_label = f'CFM + CBF (hard {hard_size})'
        safegd_label = f'SafeGD v2 + CBF measurement (hard {hard_size})'
        baseline_result = run_profile(
            cfm_label,
            cfm_args,
            shared_conditions,
            selected_trial_indices=selected_trial_indices,
            collect_trial_metadata=False,
        )
        save_subset_indices(f'{output_prefix}_indices.json', subset_info)

    results = [
        baseline_result,
        run_profile(
            safegd_label,
            safegd_args,
            shared_conditions,
            selected_trial_indices=selected_trial_indices,
            collect_trial_metadata=False,
        ),
    ]

    save_csv(f'{output_prefix}.csv', results)
    save_json(f'{output_prefix}.json', cli_args, results, subset_info=subset_info)
    save_plot(f'{output_prefix}.png', results, y_scale=cli_args.y_scale)

    for result in results:
        print(
            f"[ correction-profile ] {result['label']}: "
            f"mean={result['overall_mean']:.6f}, max={result['overall_max']:.6f}"
        )
    print(f'[ correction-profile ] Saved {output_prefix}.png')
    print(f'[ correction-profile ] Saved {output_prefix}.csv')
    print(f'[ correction-profile ] Saved {output_prefix}.json')


if __name__ == '__main__':
    main()
