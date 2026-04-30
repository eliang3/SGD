import copy
import socket

from diffuser.utils import watch

#------------------------ base ------------------------#

## automatically make experiment names for planning
## by labelling folders with these args

diffusion_args_to_watch = [
    ('prefix', ''),
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
]


plan_args_to_watch = [
    ('prefix', ''),
    ##
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
    ('value_horizon', 'V'),
    ('discount', 'd'),
    ('normalizer', ''),
    ('batch_size', 'b'),
    ##
    ('conditional', 'cond'),
]
base = {

    'diffusion': {
        ## model
        'model': 'models.TemporalUnet', # TemporalUnet, ConditionalUnet1D (Not implemented yet)
        'diffusion': 'models.GaussianDiffusion',
        'horizon': 256,
        'n_diffusion_steps': 256,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.Maze2dRenderer',

        ## dataset
        'loader': 'datasets.GoalDataset',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': ['maze2d_set_terminals'],
        'clip_denoised': True,
        'use_padding': False,
        'max_path_length': 40000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'diffusion/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 10000,
        'loss_type': 'l2',
        'n_train_steps': 2e6,
        'batch_size': 32,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 2,
        'ema_decay': 0.995,
        'save_freq': 50000,
        'sample_freq': 50000,
        'n_saves': 50,
        'save_parallel': False,
        'n_reference': 50,
        'n_samples': 10,
        'bucket': None,
        'device': 'cuda',
    },

    'plan': {
        'batch_size': 1,
        'device': 'cuda',

        ## diffusion model
        'horizon': 256,
        'n_diffusion_steps': 256,
        'normalizer': 'LimitsNormalizer',

        ## serialization
        'vis_freq': 10,
        'logbase': 'logs',
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': 'test',

        'conditional': False,

        ## loading
        'diffusion_loadpath': 'f:diffusion/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },

}

cfm = {

    'diffusion': {
        ## model
        'model': 'models.TemporalUnet', # TemporalUnet, ConditionalUnet1D (Not implemented yet)
        'diffusion': 'models.CFM',
        'horizon': 256,
        'n_diffusion_steps': 256,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.Maze2dRenderer',

        ## dataset
        'loader': 'datasets.GoalDataset',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': ['maze2d_set_terminals'],
        'clip_denoised': True,
        'use_padding': False,
        'max_path_length': 40000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'cfm/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 5000, # base: 10000
        'loss_type': 'l2',
        'n_train_steps': 1e6, # base: 2e6
        'batch_size': 64,     # base: 32
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 1, # base: 2
        'ema_decay': 0.995,
        'save_freq': 50000,
        'sample_freq': 50000,
        'n_saves': 50,
        'save_parallel': False,
        'n_reference': 50,
        'n_samples': 10,
        'bucket': None,
        'device': 'cuda',
    },

    'plan': {
        'batch_size': 1,
        'device': 'cuda',

        ## cfm model
        'horizon': 256,
        'n_diffusion_steps': 256,
        'normalizer': 'LimitsNormalizer',

        ## serialization
        'vis_freq': 10,
        'logbase': 'logs',
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': 'test',

        'conditional': False,

        ## loading
        'diffusion_loadpath': 'f:cfm/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },

}

safe_cfm = {

    'diffusion': {
        ## model
        'model': 'models.TemporalUnet',
        'diffusion': 'models.CFM',
        'horizon': 256,
        'n_diffusion_steps': 256,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.Maze2dRenderer',

        ## dataset
        'loader': 'datasets.GoalDataset',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': ['maze2d_set_terminals'],
        'clip_denoised': True,
        'use_padding': False,
        'max_path_length': 40000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'safe_cfm/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 5000,
        'loss_type': 'l2',
        'n_train_steps': 1e6,
        'batch_size': 64,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 1,
        'ema_decay': 0.995,
        'save_freq': 50000,
        'sample_freq': 50000,
        'n_saves': 50,
        'save_parallel': False,
        'n_reference': 50,
        'n_samples': 10,
        'bucket': None,
        'device': 'cuda',

        ## Safe Gradient Descent Custom Hyperparameters
        'gamma_safe': 1.0,
        'ema_beta': 0.1,
        'max_grad_norm': 10.0,
        'warmup_epochs': 50,
        'safety_ramp_epochs': 100,
        'cbf_raw_cap': 50.0,

        # Training CBF constraints for testing
        'obstacles': [
            {'order': 2, 'center': (5.6, 4.8), 'radius': 1},
            {'order': 4, 'center': (5.1, 1.8), 'radius': 1},
        ],
        'cbf_solver': 'qp',   # 'qp', 'closed_form'
        'cbf_method': 'relax', # 'robust', 'relax', 'time'
        'robust_term': 0.01,  # 0.01, 0.1
        'relax_threshold': 0.99, # 0.9999
        'eps': 10.0, # Adding missing eps attribute
        'rho': 1.0, # Adding missing rho attribute
    },

    'plan': {
        'batch_size': 1,
        'device': 'cuda',

        ## cfm model
        'horizon': 256,
        'n_diffusion_steps': 256,
        'normalizer': 'LimitsNormalizer',

        ## serialization
        'vis_freq': 10,
        'logbase': 'logs',
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': 'test',

        'conditional': False,

        ## loading
        'diffusion_loadpath': 'f:safe_cfm/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },

}

safegd_cfm_v2 = {

    'diffusion': {
        ## model
        'model': 'models.TemporalUnet',
        'diffusion': 'models.CFM',
        'horizon': 256,
        'n_diffusion_steps': 256,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.Maze2dRenderer',

        ## dataset
        'loader': 'datasets.GoalDataset',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': ['maze2d_set_terminals'],
        'clip_denoised': True,
        'use_padding': False,
        'max_path_length': 40000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'safegd_cfm_v2/',
        'exp_name': watch(diffusion_args_to_watch),

        ## warm start
        'warm_start_path': 'f:logs/{dataset}/cfm/H{horizon}_T{n_diffusion_steps}/state_700000.pt',
        'warm_start_key': 'ema',

        ## training
        'n_steps_per_epoch': 5000,
        'loss_type': 'l2',
        'n_train_steps': 200000,
        'batch_size': 64,
        'learning_rate': 1e-5,
        'gradient_accumulate_every': 1,
        'ema_decay': 0.995,
        'save_freq': 20000,
        'sample_freq': 20000,
        'n_saves': 10,
        'save_parallel': False,
        'n_reference': 50,
        'n_samples': 10,
        'bucket': None,
        'device': 'cuda',

        ## Safe Gradient Descent v2 hyperparameters
        'gamma_safe': 1.0,
        'ema_beta': 0.05,
        'max_grad_norm': 10.0,
        'warmup_epochs': 0,
        'safety_ramp_epochs': 5,
        'safety_batch_size': 4,
        'safety_nfe': 16,
        'barrier_margin': 0.02,
        'trap_threshold_train': 0.18,
        'barrier_weight': 1.0,
        'trap_weight': 10.0,
        'smooth_weight': 0.05,
        'trust_region_ratio': 0.25,
        'safety_one_shot': True,

        ## Training CBF constraints
        'obstacles': [
            {'order': 2, 'center': (5.6, 4.8), 'radius': 1},
            {'order': 4, 'center': (5.1, 1.8), 'radius': 1},
        ],
        'cbf_solver': 'closed_form',
        'cbf_method': 'relax',
        'robust_term': 0.01,
        'relax_threshold': 0.99,
        'eps': 10.0,
        'rho': 1.0,
    },

    'plan': {
        'batch_size': 1,
        'device': 'cuda',

        ## cfm model
        'horizon': 256,
        'n_diffusion_steps': 256,
        'normalizer': 'LimitsNormalizer',

        ## serialization
        'vis_freq': 10,
        'logbase': 'logs',
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': 'test',

        'conditional': False,

        ## loading
        'diffusion_loadpath': 'f:safegd_cfm_v2/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },

}

ablation_cfm = {

    'diffusion': {
        ## model
        'model': 'models.TemporalUnet',
        'diffusion': 'models.CFM',
        'horizon': 256,
        'n_diffusion_steps': 256,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.Maze2dRenderer',

        ## dataset
        'loader': 'datasets.GoalDataset',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': ['maze2d_set_terminals'],
        'clip_denoised': True,
        'use_padding': False,
        'max_path_length': 40000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'ablation_cfm/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 5000,
        'loss_type': 'l2',
        'n_train_steps': 1e6,
        'batch_size': 64,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 1,
        'ema_decay': 0.995,
        'save_freq': 50000,
        'sample_freq': 50000,
        'n_saves': 50,
        'save_parallel': False,
        'n_reference': 50,
        'n_samples': 10,
        'bucket': None,
        'device': 'cuda',

        ## Safety Filtering
        'filter_unsafe': True,
        'obstacles': [
            {'order': 2, 'center': (5.6, 4.8), 'radius': 1},
            {'order': 4, 'center': (5.1, 1.8), 'radius': 1},
        ],
        'cbf_solver': 'closed_form',
        'cbf_method': 'relax',
        'robust_term': 0.01,
        'relax_threshold': 0.99,
        'eps': 10.0,
        'rho': 1.0,
        'horizon': 256,
    },

    'plan': {
        'batch_size': 1,
        'device': 'cuda',

        ## cfm model
        'horizon': 256,
        'n_diffusion_steps': 256,
        'normalizer': 'LimitsNormalizer',

        ## serialization
        'vis_freq': 10,
        'logbase': 'logs',
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': 'test',

        'conditional': False,

        ## loading
        'diffusion_loadpath': 'f:ablation_cfm/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },

}

safegd_cfm_v2_filtered = copy.deepcopy(safegd_cfm_v2)
safegd_cfm_v2_filtered['diffusion'].update({
    'prefix': 'safegd_cfm_v2_filtered/',
    'filter_unsafe': True,
    'warm_start_path': 'f:logs/{dataset}/ablation_cfm/H{horizon}_T{n_diffusion_steps}/state_940000.pt',
})
safegd_cfm_v2_filtered['plan'].update({
    'diffusion_loadpath': 'f:safegd_cfm_v2_filtered/H{horizon}_T{n_diffusion_steps}',
})

#------------------------ overrides ------------------------#

'''
    maze2d maze episode steps:
        umaze: 150
        medium: 250
        large: 600
'''

maze2d_umaze_v1 = {
    'diffusion': {
        'horizon': 128,
        'n_diffusion_steps': 64,
    },
    'plan': {
        'horizon': 128,
        'n_diffusion_steps': 64,
    },
}

maze2d_large_v1 = {
    'diffusion': {
        'horizon': 384,
        'n_diffusion_steps': 256,  # 256 debug
    },
    'plan': {
        'horizon': 384,
        'n_diffusion_steps': 256,  # 256 debug

        # Safety enabled
        'safety_enabled': True,  # True, False
        # (If you want to use naive FM, you also need to change conditional_sample in cfm.py)

        # One Shot Initialization
        'one_shot_enabled': True,  # True, False

        ## CBF for flow matching
        'obstacles': [
            {'order': 2, 'center': (5.6, 4.8), 'radius': 1},
            {'order': 4, 'center': (5.1, 1.8), 'radius': 1},
        ],
        #     'obstacles': [
        #     {'order': 2, 'center': (5.8, 5.0), 'radius': 1},
        #     {'order': 4, 'center': (5.3, 2.0), 'radius': 1},
        # ],
        'cbf_solver': 'closed_form',   # 'qp', 'closed_form'
        'cbf_method': 'relax', # 'robust', 'relax', 'time'
        'robust_term': 0.01,  # 0.01, 0.1
        'relax_threshold': 0.99, # 0.9999
        'eps': 10.0, # Adding missing eps attribute
        'rho': 1.0, # Adding missing rho attribute

        # set suffix
        'suffix': 'test'
    },
}
