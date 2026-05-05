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

base = {
    'diffusion': {
        ## model
        'model': 'models.TemporalUnet',
        'diffusion': 'models.GaussianDiffusion',
        'horizon': 32,
        'n_diffusion_steps': 100,
        'action_weight': 10,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 4, 8),
        'renderer': 'utils.MuJoCoRenderer',

        ## dataset
        'loader': 'datasets.SequenceDataset',
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': [],
        'clip_denoised': True,
        'use_padding': True,
        'max_path_length': 1000,

        ## serialization
        'logbase': 'logs',
        'prefix': 'diffusion/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 10000,
        'loss_type': 'l2',
        'n_train_steps': 1e6,
        'batch_size': 32,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 2,
        'ema_decay': 0.995,
        'save_freq': 1000,
        'sample_freq': 1000,
        'n_saves': 5,
        'save_parallel': False,
        'n_reference': 8,
        'n_samples': 2,
        'bucket': None,
        'device': 'cuda',
    },
}

#------------------------ methods ------------------------#

cfm = copy.deepcopy(base)
cfm['diffusion'].update({
    'diffusion': 'models.CFM',
    'prefix': 'cfm/',
    'n_steps_per_epoch': 5000,
    'n_train_steps': 200000,
    'batch_size': 64,
    'gradient_accumulate_every': 1,
    'save_freq': 20000,
    'sample_freq': 20000,
    'n_saves': 10,
})

safegd_cfm_v2 = copy.deepcopy(cfm)
safegd_cfm_v2['diffusion'].update({
    'prefix': 'safegd_cfm_v2/',
    'warm_start_path': 'f:logs/{dataset}/cfm/H{horizon}_T{n_diffusion_steps}/state_180000.pt',
    'warm_start_key': 'ema',
    'n_train_steps': 200000,
    'learning_rate': 1e-5,
    'save_freq': 20000,
    'sample_freq': 20000,

    ## SafeGD v2 hyperparameters
    'safety_type': 'walker2d_upright',
    'gamma_safe': 1.0,
    'ema_beta': 0.05,
    'max_grad_norm': 10.0,
    'warmup_epochs': 0,
    'safety_ramp_epochs': 5,
    'safety_batch_size': 4,
    'safety_nfe': 16,
    'barrier_margin': 0.02,
    'trap_threshold_train': 0.50,
    'barrier_weight': 1.0,
    'trap_weight': 1.0,
    'smooth_weight': 0.01,
    'trust_region_ratio': 0.25,
    'safety_one_shot': True,
})

#------------------------ overrides ------------------------#

## put environment-specific overrides here

walker2d_medium_expert_v2 = {
    'diffusion': {
        'horizon': 32,
        'n_diffusion_steps': 100,
        'renderer': 'utils.MuJoCoRenderer',
    },
}

halfcheetah_medium_expert_v2 = {
    'diffusion': {
        'horizon': 16,
    },
}
