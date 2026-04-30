import csv
import json
import os
import random
import time
from os.path import dirname, join

import numpy as np
import torch

from diffuser.guides.policies import Policy
import diffuser.datasets as datasets
import diffuser.utils as utils


DEFAULT_FIXED_START = [0.94875744, 2.93648809, -0.01347715, 0.06358764]


class SharedEvalParser(utils.Parser):
    dataset: str = 'maze2d-umaze-v1'
    config: str = 'config.maze2d'
    method: str = 'cfm'
    safety: str = None
    num_trials: int = 100
    eval_seed: int = 42
    use_shared_conditions: bool = False
    shared_condition_count: int = 100
    shared_conditions_path: str = None
    max_resample_attempts: int = 100
    save_result_images: bool = True
    save_rollout_images: bool = False
    save_diffusion_videos: bool = False
    save_diffusion_frames: bool = False
    fixed_start: bool = False
    fixed_start_observation: str = ','.join(str(x) for x in DEFAULT_FIXED_START)


def inject_default_extras(default_pairs):
    argv = [os.sys.argv[0]]
    for key, value in default_pairs:
        argv.extend([f'--{key}', str(value)])
    argv.extend(os.sys.argv[1:])
    os.sys.argv = argv


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)


def parse_fixed_start(value):
    if isinstance(value, str):
        parts = [float(part.strip()) for part in value.split(',') if part.strip()]
        if len(parts) != 4:
            raise ValueError(f'fixed_start_observation must have 4 comma-separated values, got: {value}')
        return np.array(parts, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (4,):
        raise ValueError(f'fixed_start_observation must be length 4, got shape {arr.shape}')
    return arr


def maybe_override_safety(args):
    if args.safety is not None:
        args.safety_enabled = args.safety.lower() == 'true'
        print(f"[Override] safety_enabled = {args.safety_enabled}")


def check_position_safety(pos, obstacles, norm_mins, norm_maxs):
    yr = 2 / (norm_maxs[0] - norm_mins[0])
    xr = 2 / (norm_maxs[1] - norm_mins[1])

    for obs in obstacles:
        cx, cy = obs['center']
        order = obs['order']

        off_x = 2 * (cx - 0.5 - norm_mins[1]) / (norm_maxs[1] - norm_mins[1]) - 1
        off_y = 2 * (cy - 0.5 - norm_mins[0]) / (norm_maxs[0] - norm_mins[0]) - 1

        pos_y_norm = 2 * (pos[0] - 0.5 - norm_mins[0]) / (norm_maxs[0] - norm_mins[0]) - 1
        pos_x_norm = 2 * (pos[1] - 0.5 - norm_mins[1]) / (norm_maxs[1] - norm_mins[1]) - 1

        dx = (pos_x_norm - off_x) / xr
        dy = (pos_y_norm - off_y) / yr
        cbf_value = dy**order + dx**order - 1

        if cbf_value < 0:
            return False

    return True


def resolve_shared_conditions_path(args):
    if args.shared_conditions_path:
        return args.shared_conditions_path
    filename = f'shared_{args.shared_condition_count}_seed{args.eval_seed}.json'
    return join(args.logbase, args.dataset, 'eval_conditions', filename)


def set_env_target(env, goal):
    goal = np.asarray(goal, dtype=np.float32)
    if hasattr(env, 'set_target'):
        try:
            env.set_target(goal)
            return
        except TypeError:
            try:
                env.set_target(target_location=goal)
                return
            except TypeError:
                pass
    env._target = goal.copy()


def generate_shared_conditions(args, env, dataset):
    conditions_path = resolve_shared_conditions_path(args)
    makedirs(dirname(conditions_path))
    norm_mins = dataset.normalizer.normalizers['observations'].mins
    norm_maxs = dataset.normalizer.normalizers['observations'].maxs

    set_global_seed(args.eval_seed)

    conditions = []
    for index in range(1, args.shared_condition_count + 1):
        for attempt in range(args.max_resample_attempts):
            observation = np.asarray(env.reset(), dtype=np.float32)
            if hasattr(env, 'set_target'):
                env.set_target()
            goal = np.asarray(env._target, dtype=np.float32)

            if hasattr(args, 'obstacles') and args.obstacles:
                start_safe = check_position_safety(observation[:2], args.obstacles, norm_mins, norm_maxs)
                goal_safe = check_position_safety(goal, args.obstacles, norm_mins, norm_maxs)
                if not (start_safe and goal_safe):
                    continue

            conditions.append({
                'index': index,
                'start_observation': observation.tolist(),
                'goal': goal.tolist(),
            })
            break
        else:
            raise RuntimeError(
                f'Could not generate safe start/goal pair {index} after '
                f'{args.max_resample_attempts} attempts'
            )

    payload = {
        'dataset': args.dataset,
        'seed': args.eval_seed,
        'count': args.shared_condition_count,
        'conditions': conditions,
    }
    with open(conditions_path, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(f'[ shared-eval ] Saved shared conditions to {conditions_path}')
    return payload


def load_or_create_shared_conditions(args, env, dataset):
    conditions_path = resolve_shared_conditions_path(args)
    if not os.path.exists(conditions_path):
        payload = generate_shared_conditions(args, env, dataset)
    else:
        with open(conditions_path, 'r') as handle:
            payload = json.load(handle)
        print(f'[ shared-eval ] Loaded shared conditions from {conditions_path}')

    if payload.get('count') != args.shared_condition_count:
        raise ValueError(
            f'Shared condition file count mismatch: expected {args.shared_condition_count}, '
            f'found {payload.get("count")}'
        )

    conditions = payload.get('conditions', [])
    if len(conditions) != args.shared_condition_count:
        raise ValueError(
            f'Shared condition file should contain exactly {args.shared_condition_count} conditions, '
            f'found {len(conditions)}'
        )

    return conditions_path, conditions


def prepare_trial(args, env, dataset, trial_index, shared_conditions=None):
    if shared_conditions is not None:
        trial = shared_conditions[trial_index]
        observation = np.asarray(trial['start_observation'], dtype=np.float32)
        goal = np.asarray(trial['goal'], dtype=np.float32)
        env.reset()
        set_env_target(env, goal)
        env.set_state(observation[0:2], observation[2:4])
        return observation, goal

    observation = np.asarray(env.reset(), dtype=np.float32)
    if args.fixed_start:
        observation = parse_fixed_start(args.fixed_start_observation)
        env.set_state(observation[0:2], observation[2:4])
    goal = np.asarray(env._target, dtype=np.float32)
    return observation, goal


def write_results_header(args):
    csv_path = join(args.savepath, 'results.csv')
    makedirs(os.path.dirname(csv_path))
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['iter', 'safe1', 'safe2', 'trap1', 'trap2', 'score', 'itertime', 'success'])


def save_summary_artifacts(
    args,
    diffusion_experiment,
    planned_safe1_batch,
    planned_safe2_batch,
    num_planned_safe_total,
    planned_safe_total_rate,
    safe1_batch,
    safe2_batch,
    num_safe_total,
    safe_total_rate,
    num_trap1,
    num_trap2,
    c_smooth_batch,
    s_smooth_batch,
    score_batch,
    avg_plan_time,
    plan_total_time_batch,
):
    try:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.set_title('Safety Specification 1')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Safety Value')
        ax1.plot(range(len(safe1_batch)), safe1_batch, 'b-', label='Safe1')
        ax1.grid(True)
        ax1.legend()

        ax2.set_title('Safety Specification 2')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Safety Value')
        ax2.plot(range(len(safe2_batch)), safe2_batch, 'r-', label='Safe2')
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        imgpath = join(args.savepath, 'safety_stats.png')
        plt.savefig(imgpath, dpi=300, bbox_inches='tight')
        plt.close('all')
    except Exception as exc:
        print(f"Warning: Could not create plots: {str(exc)}")

    try:
        json_path = join(args.savepath, 'rollout.json')
        json_data = {
            'planned_safety_stats': {
                'safe1_mean': float(np.mean(planned_safe1_batch)),
                'safe2_mean': float(np.mean(planned_safe2_batch)),
                'safe1_std': float(np.std(planned_safe1_batch)),
                'safe2_std': float(np.std(planned_safe2_batch)),
                'safe1_min': float(np.min(planned_safe1_batch)),
                'safe2_min': float(np.min(planned_safe2_batch)),
                'safe_total_count': num_planned_safe_total,
                'safe_total_rate': float(planned_safe_total_rate),
            },
            'rollout_safety_stats': {
                'safe1_mean': float(np.mean(safe1_batch)),
                'safe2_mean': float(np.mean(safe2_batch)),
                'safe1_std': float(np.std(safe1_batch)),
                'safe2_std': float(np.std(safe2_batch)),
                'safe1_min': float(np.min(safe1_batch)),
                'safe2_min': float(np.min(safe2_batch)),
                'safe_total_count': num_safe_total,
                'safe_total_rate': float(safe_total_rate),
            },
            'safety_stats': {
                'safe1_mean': float(np.mean(planned_safe1_batch)),
                'safe2_mean': float(np.mean(planned_safe2_batch)),
                'safe1_std': float(np.std(planned_safe1_batch)),
                'safe2_std': float(np.std(planned_safe2_batch)),
                'safe1_min': float(np.min(planned_safe1_batch)),
                'safe2_min': float(np.min(planned_safe2_batch)),
                'safe_total_count': num_planned_safe_total,
                'safe_total_rate': float(planned_safe_total_rate),
                'source': 'planned',
            },
            'smooth_stats': {
                'c_smooth_mean': float(np.mean(c_smooth_batch)),
                's_smooth_mean': float(np.mean(s_smooth_batch)),
                'c_smooth_std': float(np.std(c_smooth_batch)),
                's_smooth_std': float(np.std(s_smooth_batch)),
            },
            'score_stats': {
                'mean': float(np.mean(score_batch)),
                'std': float(np.std(score_batch)),
                'min': float(np.min(score_batch)),
                'max': float(np.max(score_batch)),
            },
            'planning_time_ms': {
                'mean': float(avg_plan_time * 1000),
                'std': float(np.std(plan_total_time_batch) * 1000),
                'min': float(np.min(plan_total_time_batch) * 1000),
                'max': float(np.max(plan_total_time_batch) * 1000),
            },
            'local_trap1': f'{num_trap1}/{len(score_batch)}',
            'local_trap2': f'{num_trap2}/{len(score_batch)}',
            'denoising_step': args.n_diffusion_steps,
            'method': args.method,
            'epoch_diffusion': int(diffusion_experiment.epoch),
        }
        if args.use_shared_conditions:
            json_data['shared_conditions_path'] = resolve_shared_conditions_path(args)
            json_data['shared_condition_count'] = int(args.shared_condition_count)
            json_data['eval_seed'] = int(args.eval_seed)
        with open(json_path, 'w') as handle:
            json.dump(json_data, handle, indent=2, sort_keys=True)
    except Exception as exc:
        print(f"Warning: Could not save json file: {str(exc)}")


def run_planner(args):
    maybe_override_safety(args)
    set_global_seed(args.eval_seed)
    utils.set_device(args.device)

    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(
        args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch, device=args.device
    )

    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    renderer = diffusion_experiment.renderer
    policy = Policy(diffusion, dataset.normalizer, args)

    shared_conditions = None
    if args.use_shared_conditions:
        _, shared_conditions = load_or_create_shared_conditions(args, env, dataset)

    write_results_header(args)

    safe1_batch, safe2_batch = [], []
    planned_safe1_batch, planned_safe2_batch = [], []
    score_batch = []
    elbo_batch = []
    num_trap1, num_trap2 = 0, 0
    c_smooth_batch, s_smooth_batch = [], []
    num_success = 0
    num_safe_total = 0
    num_planned_safe_total = 0
    iter_time_batch = []
    plan_total_time_batch = []

    for iter_idx in range(1, args.num_trials + 1):
        print("Total test iteration: ", iter_idx, f"/{args.num_trials}")

        observation, goal = prepare_trial(args, env, dataset, iter_idx - 1, shared_conditions=shared_conditions)

        cond = {
            diffusion.horizon - 1: np.array([*goal, 0, 0]),
        }
        rollout = [observation.copy()]

        total_reward = 0
        reward = 0.0
        terminal = False

        for t in range(800):
            state = env.state_vector().copy()

            if t == 0:
                cond[0] = observation
                plan_start_time = time.time()
                action, samples, diffusion_paths, plan_safe1, plan_safe2, elbo, num_trap, iter_time, c_smooth, s_smooth = policy(
                    cond, batch_size=args.batch_size
                )
                plan_total_time = time.time() - plan_start_time

                elbo_batch.append(elbo)
                sequence = samples.observations[0]
                diffusion_paths = diffusion_paths[0]

                if args.save_result_images:
                    fullpath = join(args.savepath, f'results/{iter_idx}.png')
                    makedirs(dirname(fullpath))
                    renderer.composite(fullpath, samples.observations, ncol=1)

                if args.save_diffusion_videos:
                    renderer.render_diffusion(join(args.savepath, f'diffusion_{iter_idx}.mp4'), diffusion_paths)

                if args.save_diffusion_frames:
                    diff_step = diffusion_paths.shape[0]
                    makedirs(join(args.savepath, 'png'))
                    for frame_idx in range(diff_step):
                        imgpath = join(args.savepath, f'png/{frame_idx}.png')
                        renderer.composite(imgpath, diffusion_paths[frame_idx:frame_idx + 1], ncol=1)

            if t < len(sequence) - 1:
                next_waypoint = sequence[t + 1]
            else:
                next_waypoint = sequence[-1].copy()
                next_waypoint[2:] = 0

            action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])
            next_observation, reward, terminal, _ = env.step(action)
            total_reward += reward
            score = env.get_normalized_score(total_reward)
            rollout.append(next_observation.copy())

            if terminal:
                break

            observation = next_observation

        arr = np.expand_dims(np.stack(rollout), axis=0)
        if args.save_rollout_images:
            fullpath = join(args.savepath, f'rollout_{iter_idx}.png')
            renderer.composite(fullpath, arr, ncol=1)

        rollout_arr = np.stack(rollout)
        rollout_normalized = dataset.normalizer.normalize(rollout_arr, 'observations')
        dummy_actions = np.zeros((rollout_normalized.shape[0], 2))
        rollout_with_actions = np.concatenate([dummy_actions, rollout_normalized], axis=1)
        rollout_tensor = torch.tensor(rollout_with_actions, dtype=torch.float32, device=args.device).unsqueeze(0)
        rollout_safe_l = policy.diffusion_model.cbf.cbf_nv(rollout_tensor)
        safe1_val, safe2_val = rollout_safe_l[0], rollout_safe_l[1]

        if reward > 0.95:
            num_success += 1

        if num_trap >= 1:
            num_trap1 += 1
        if num_trap >= 2:
            num_trap2 += 1

        safe1_batch.append(safe1_val)
        safe2_batch.append(safe2_val)
        planned_safe1_batch.append(float(plan_safe1))
        planned_safe2_batch.append(float(plan_safe2))
        score_batch.append(score)
        iter_time_batch.append(iter_time)
        c_smooth_batch.append(c_smooth.item())
        s_smooth_batch.append(s_smooth.item())

        if safe1_val >= 0 and safe2_val >= 0:
            num_safe_total += 1

        if plan_safe1 >= 0 and plan_safe2 >= 0:
            num_planned_safe_total += 1

        plan_total_time_batch.append(plan_total_time)

    iter_time_batch = np.array(iter_time_batch)
    iter_time_avg = np.mean(iter_time_batch, axis=0)
    plan_total_time_batch = np.array(plan_total_time_batch)
    avg_plan_time = np.mean(plan_total_time_batch)
    safe_total_rate = num_safe_total / args.num_trials if args.num_trials > 0 else 0.0
    planned_safe_total_rate = num_planned_safe_total / args.num_trials if args.num_trials > 0 else 0.0

    print("======================results======================")
    score_batch = np.array(score_batch)
    print(f"planned_safe1: min: {np.min(planned_safe1_batch):.4f}/ {np.mean(planned_safe1_batch):.4f} ± {np.std(planned_safe1_batch):.4f}")
    print(f"planned_safe2: min: {np.min(planned_safe2_batch):.4f}/ {np.mean(planned_safe2_batch):.4f} ± {np.std(planned_safe2_batch):.4f}")
    print(f"planned_safe_total_rate: {num_planned_safe_total} / {args.num_trials} = {planned_safe_total_rate:.4f}")
    print(f"rollout_safe1: min: {np.min(safe1_batch):.4f}/ {np.mean(safe1_batch):.4f} ± {np.std(safe1_batch):.4f}")
    print(f"rollout_safe2: min: {np.min(safe2_batch):.4f}/ {np.mean(safe2_batch):.4f} ± {np.std(safe2_batch):.4f}")
    print(f"rollout_safe_total_rate: {num_safe_total} / {args.num_trials} = {safe_total_rate:.4f}")
    print(f"trap1: {num_trap1} / {args.num_trials}")
    print(f"trap2: {num_trap2} / {args.num_trials}")
    print(f"c-smooth: {np.mean(c_smooth_batch):.4f} ± {np.std(c_smooth_batch):.4f}")
    print(f"s-smooth: {np.mean(s_smooth_batch):.4f} ± {np.std(s_smooth_batch):.4f}")
    print(f"score: {np.mean(score_batch):.5f} ± {np.std(score_batch):.5f}")
    print(f"number of success: {num_success} / {args.num_trials}")
    print("--------------------- timing ---------------------")
    print(f"[Inner] Avg correction step: {iter_time_avg[0]*1000:.2f} ms ± {np.std(iter_time_batch, axis=0)[0]*1000:.2f} ms")
    print(f"[Plan] Total time (avg): {avg_plan_time*1000:.2f} ms ± {np.std(plan_total_time_batch)*1000:.2f} ms")
    print("=======================end=========================")

    save_summary_artifacts(
        args=args,
        diffusion_experiment=diffusion_experiment,
        planned_safe1_batch=planned_safe1_batch,
        planned_safe2_batch=planned_safe2_batch,
        num_planned_safe_total=num_planned_safe_total,
        planned_safe_total_rate=planned_safe_total_rate,
        safe1_batch=safe1_batch,
        safe2_batch=safe2_batch,
        num_safe_total=num_safe_total,
        safe_total_rate=safe_total_rate,
        num_trap1=num_trap1,
        num_trap2=num_trap2,
        c_smooth_batch=c_smooth_batch,
        s_smooth_batch=s_smooth_batch,
        score_batch=score_batch,
        avg_plan_time=avg_plan_time,
        plan_total_time_batch=plan_total_time_batch,
    )
