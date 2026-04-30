import os
import copy
import numpy as np
import torch
import einops
import pdb

from .arrays import batch_to_device, to_np, to_device, apply_dict
from .timer import Timer
from .cloud import sync_logs

def cycle(dl):
    while True:
        for data in dl:
            yield data

class EMA():
    '''
        empirical moving average
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer,
        ema_decay=0.995,
        train_batch_size=32,
        train_lr=2e-5,
        gradient_accumulate_every=2,
        step_start_ema=2000,
        update_ema_every=10, # original is 10
        log_freq=100,
        sample_freq=1000,
        save_freq=1000,
        label_freq=100000,
        save_parallel=False,
        results_folder='./results',
        n_reference=8,
        n_samples=2,
        bucket=None,
        num_workers=1,
        method='cfm',
        gamma_safe=1.0,
        ema_beta_safe=0.1,
        max_grad_norm=10.0,
        warmup_epochs=50,
        safety_ramp_epochs=100,
        cbf_raw_cap=50.0,
        safety_batch_size=4,
        safety_nfe=16,
        barrier_margin=0.02,
        trap_threshold_train=0.18,
        barrier_weight=1.0,
        trap_weight=10.0,
        smooth_weight=0.05,
        trust_region_ratio=0.25,
        safety_one_shot=True,
    ):
        super().__init__()
        self.method = method
        self.gamma_safe = gamma_safe
        self.ema_beta_safe = ema_beta_safe
        self.max_grad_norm = max_grad_norm
        self.warmup_epochs = warmup_epochs
        self.safety_ramp_epochs = safety_ramp_epochs
        self.cbf_raw_cap = cbf_raw_cap
        self.safety_batch_size = safety_batch_size
        self.safety_nfe = safety_nfe
        self.barrier_margin = barrier_margin
        self.trap_threshold_train = trap_threshold_train
        self.barrier_weight = barrier_weight
        self.trap_weight = trap_weight
        self.smooth_weight = smooth_weight
        self.trust_region_ratio = trust_region_ratio
        self.safety_one_shot = safety_one_shot

        self.ema_h_plus = 0.0
        self.ema_c_plus = None
        self.eps_c = 1e-12
        self.model = diffusion_model
        self.ema_model = self.model
        self.ema = EMA(ema_decay)
        #self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every

        self.step_start_ema = step_start_ema
        self.log_freq = log_freq
        self.sample_freq = sample_freq
        self.save_freq = save_freq
        self.label_freq = label_freq
        self.save_parallel = save_parallel

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.dataset = dataset
        #self.collate_fn_repeat = self.dataset.collate_fn_repeat
        #self.collate_fn = self.dataset.collate_fn

        self.dataloader = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=train_batch_size,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=True,
            #collate_fn=self.collate_fn
        ))
        #vis_fn = lambda batch: self.collate_fn_repeat(batch, 10)
        self.dataloader_vis = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=1, num_workers=0, shuffle=True,
            pin_memory=True, #collate_fn=vis_fn
        ))
        self.renderer = renderer
        if self.method in ('safegd_cfm_v2', 'safegd_cfm_v2_filtered'):
            self.optimizer = torch.optim.SGD(diffusion_model.parameters(), lr=train_lr)
        else:
            self.optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=train_lr)

        self.logdir = results_folder
        self.bucket = bucket
        self.n_reference = n_reference
        self.n_samples = n_samples

        self.reset_parameters()
        self.step = 0

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    #-----------------------------------------------------------------------------#
    #------------------------------------ api ------------------------------------#
    #-----------------------------------------------------------------------------#

    def _flatten_grads(self, grads):
        flat = []
        for p, g in zip(self.model.parameters(), grads):
            if g is None:
                flat.append(torch.zeros_like(p).reshape(-1))
            else:
                flat.append(g.reshape(-1))
        return torch.cat(flat)

    def _clip_vector(self, vec):
        norm = torch.norm(vec)
        if not torch.isfinite(norm):
             return vec
        if norm > self.max_grad_norm:
            vec = vec * (self.max_grad_norm / (norm + 1e-12))
        return vec

    def compute_grad_vector(self, loss):
        grads = torch.autograd.grad(
            loss,
            tuple(self.model.parameters()),
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        return self._flatten_grads(grads)

    def safety_weight(self, epoch):
        if epoch < self.warmup_epochs:
            return 0.0
        if self.safety_ramp_epochs <= 0:
            return 1.0
        phase = min(1.0, (epoch - self.warmup_epochs) / max(1, self.safety_ramp_epochs))
        return float(phase)

    def _assign_grad_vector(self, update):
        self.optimizer.zero_grad(set_to_none=True)
        offset = 0
        for p in self.model.parameters():
            numel = p.numel()
            p.grad = update[offset:offset + numel].view_as(p).clone()
            offset += numel

    def _safegd_update(self, g, c_bar, h_bar, w_safe, use_trust_region=False):
        c_norm_sq = torch.dot(c_bar, c_bar).item()
        if w_safe <= 0.0 or c_norm_sq < self.eps_c:
            return g, 0.0, 0.0

        numerator = self.gamma_safe * h_bar - torch.dot(c_bar, g).item()
        lambda_star = max(0.0, numerator / (c_norm_sq + 1e-18))
        safe_update = (w_safe * lambda_star) * c_bar

        g_norm = torch.norm(g).item()
        safe_norm = torch.norm(safe_update).item()
        if use_trust_region and safe_norm > 0.0:
            max_safe_norm = self.trust_region_ratio * max(g_norm, 1e-12)
            if safe_norm > max_safe_norm:
                scale = max_safe_norm / (safe_norm + 1e-12)
                safe_update = safe_update * scale
                lambda_star *= scale
                safe_norm = torch.norm(safe_update).item()

        safe_update_ratio = safe_norm / (g_norm + 1e-12)
        update = g + safe_update
        return update, lambda_star, safe_update_ratio

    def train(self, n_train_steps):

        timer = Timer()
        for step in range(n_train_steps):
            for i in range(self.gradient_accumulate_every):
                batch = next(self.dataloader)
                batch = batch_to_device(batch)

                if self.method == 'safe_cfm':
                    loss_fm, infos = self.model.loss(*batch)
                    loss_fm = loss_fm / self.gradient_accumulate_every
                    g = self.compute_grad_vector(loss_fm)
                    g = self._clip_vector(g)

                    cbf_batch = next(self.dataloader)
                    cbf_batch = batch_to_device(cbf_batch)
                    alpha_cbf = getattr(self.model.cbf, 'alpha', 10.0) if hasattr(self.model, 'cbf') else 10.0
                    loss_h = self.model.cbf_penalty_loss(*cbf_batch, alpha_cbf=alpha_cbf, cbf_raw_cap=self.cbf_raw_cap)
                    loss_h = loss_h / self.gradient_accumulate_every

                    c_plus = self.compute_grad_vector(loss_h)
                    c_plus = self._clip_vector(c_plus)

                    self.ema_h_plus = (1.0 - self.ema_beta_safe) * self.ema_h_plus + self.ema_beta_safe * float(loss_h.item() * self.gradient_accumulate_every)
                    if self.ema_c_plus is None:
                        self.ema_c_plus = c_plus.detach().clone()
                    else:
                        self.ema_c_plus = (1.0 - self.ema_beta_safe) * self.ema_c_plus + self.ema_beta_safe * c_plus.detach()

                    c_bar = self.ema_c_plus
                    h_bar = self.ema_h_plus

                    epoch_equiv = self.step / 5000.0  # Approx epoch
                    w_safe = self.safety_weight(epoch_equiv)

                    update, lambda_star, _ = self._safegd_update(g, c_bar, h_bar, w_safe)

                    update = self._clip_vector(update)
                    self._assign_grad_vector(update)

                    loss = loss_fm
                    infos['loss_h'] = loss_h.item() * self.gradient_accumulate_every
                    infos['lam'] = lambda_star
                    infos['w_safe'] = w_safe
                elif self.method in ('safegd_cfm_v2', 'safegd_cfm_v2_filtered'):
                    loss_fm, infos = self.model.loss(*batch)
                    loss_fm = loss_fm / self.gradient_accumulate_every
                    g = self.compute_grad_vector(loss_fm)
                    g = self._clip_vector(g)

                    safety_batch = next(self.dataloader)
                    safety_batch = batch_to_device(safety_batch)
                    loss_safe, safety_infos = self.model.trajectory_safety_loss(
                        *safety_batch,
                        safety_batch_size=self.safety_batch_size,
                        safety_nfe=self.safety_nfe,
                        barrier_margin=self.barrier_margin,
                        trap_threshold=self.trap_threshold_train,
                        barrier_weight=self.barrier_weight,
                        trap_weight=self.trap_weight,
                        smooth_weight=self.smooth_weight,
                        one_shot=self.safety_one_shot,
                    )
                    loss_safe = loss_safe / self.gradient_accumulate_every
                    c_plus = self.compute_grad_vector(loss_safe)
                    c_plus = self._clip_vector(c_plus)

                    self.ema_h_plus = (1.0 - self.ema_beta_safe) * self.ema_h_plus + self.ema_beta_safe * float(loss_safe.item() * self.gradient_accumulate_every)
                    if self.ema_c_plus is None:
                        self.ema_c_plus = c_plus.detach().clone()
                    else:
                        self.ema_c_plus = (1.0 - self.ema_beta_safe) * self.ema_c_plus + self.ema_beta_safe * c_plus.detach()

                    epoch_equiv = self.step / 5000.0
                    w_safe = self.safety_weight(epoch_equiv)
                    update, lambda_star, safe_update_ratio = self._safegd_update(
                        g,
                        self.ema_c_plus,
                        self.ema_h_plus,
                        w_safe,
                        use_trust_region=True,
                    )
                    update = self._clip_vector(update)
                    self._assign_grad_vector(update)

                    loss = loss_fm
                    infos['loss_fm'] = loss_fm.item() * self.gradient_accumulate_every
                    infos['loss_safe'] = loss_safe.item() * self.gradient_accumulate_every
                    infos['loss_barrier'] = float(safety_infos['loss_barrier'].item())
                    infos['loss_trap'] = float(safety_infos['loss_trap'].item())
                    infos['loss_smooth'] = float(safety_infos['loss_smooth'].item())
                    infos['bs_min'] = float(safety_infos['bs_min'].item())
                    infos['lam'] = lambda_star
                    infos['w_safe'] = w_safe
                    infos['safe_update_ratio'] = safe_update_ratio
                else:
                    loss, infos = self.model.loss(*batch)
                    loss = loss / self.gradient_accumulate_every
                    loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad()

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            if self.step % self.save_freq == 0:
                label = self.step // self.label_freq * self.label_freq
                self.save(label)

            if self.step % self.log_freq == 0:
                infos_str = ' | '.join([f'{key}: {val:8.4f}' for key, val in infos.items()])
                #print(f'{self.step}: {loss:8.4f} | {infos_str} | t: {timer():8.4f}')
                print(f'{self.step}: {loss.item()*self.gradient_accumulate_every:8.4f} | {infos_str} | t: {timer():8.4f}')

            if self.step == 0 and self.sample_freq:
                self.render_reference(self.n_reference)

            if self.sample_freq and self.step % self.sample_freq == 0:
                self.render_samples(n_samples=self.n_samples)

            self.step += 1

    def save(self, epoch):
        '''
            saves model and ema to disk;
            syncs to storage bucket if a bucket is specified
        '''
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict()
        }
        savepath = os.path.join(self.logdir, f'state_{epoch}.pt')
        torch.save(data, savepath)
        print(f'[ utils/training ] Saved model to {savepath}')
        if self.bucket is not None:
            sync_logs(self.logdir, bucket=self.bucket, background=self.save_parallel)

    def load(self, epoch):
        '''
            loads model and ema from disk
        '''
        loadpath = os.path.join(self.logdir, f'state_{epoch}.pt')
        data = torch.load(loadpath, map_location=next(self.model.parameters()).device)

        self.step = data['step']
        self.model.load_state_dict(data['model'])
        self.ema_model.load_state_dict(data['ema'])

    #-----------------------------------------------------------------------------#
    #--------------------------------- rendering ---------------------------------#
    #-----------------------------------------------------------------------------#

    def render_reference(self, batch_size=10):
        '''
            renders training points
        '''

        ## get a temporary dataloader to load a single batch
        dataloader_tmp = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=batch_size, num_workers=0, shuffle=True,
            pin_memory=True,
            #collate_fn=self.collate_fn
        ))
        batch = dataloader_tmp.__next__()
        dataloader_tmp.close()

        ## get trajectories and condition at t=0 from batch
        trajectories = to_np(batch.trajectories)
        conditions = to_np(batch.conditions[0])[:,None]

        ## [ batch_size x horizon x observation_dim ]
        normed_observations = trajectories[:, :, self.dataset.action_dim:]
        observations = self.dataset.normalizer.unnormalize(normed_observations, 'observations')

        # from diffusion.datasets.preprocessing import blocks_cumsum_quat
        # # observations = conditions + blocks_cumsum_quat(deltas)
        # observations = conditions + deltas.cumsum(axis=1)

        #### @TODO: remove block-stacking specific stuff
        # from diffusion.datasets.preprocessing import blocks_euler_to_quat, blocks_add_kuka
        # observations = blocks_add_kuka(observations)
        ####

        savepath = os.path.join(self.logdir, f'_sample-reference.png')
        self.renderer.composite(savepath, observations)


    def render_samples(self, batch_size=2, n_samples=2):
        '''
            renders samples from (ema) diffusion model
        '''
        for i in range(batch_size):
            ## get a single datapoint
            batch = self.dataloader_vis.__next__()
            device = next(self.ema_model.parameters()).device
            conditions = to_device(batch.conditions, device)

            ## repeat each item in conditions `n_samples` times
            conditions = apply_dict(
                einops.repeat,
                conditions,
                'b d -> (repeat b) d', repeat=n_samples,
            )

            ## [ n_samples x horizon x (action_dim + observation_dim) ]
            samples = self.ema_model.conditional_sample(conditions, record_traj = False)
            samples = to_np(samples)

            ## [ n_samples x horizon x observation_dim ]
            normed_observations = samples[:, :, self.dataset.action_dim:]

            # [ 1 x 1 x observation_dim ]
            normed_conditions = to_np(batch.conditions[0])[:,None]

            # from diffusion.datasets.preprocessing import blocks_cumsum_quat
            # observations = conditions + blocks_cumsum_quat(deltas)
            # observations = conditions + deltas.cumsum(axis=1)

            ## [ n_samples x (horizon + 1) x observation_dim ]
            normed_observations = np.concatenate([
                np.repeat(normed_conditions, n_samples, axis=0),
                normed_observations
            ], axis=1)

            ## [ n_samples x (horizon + 1) x observation_dim ]
            observations = self.dataset.normalizer.unnormalize(normed_observations, 'observations')

            #### @TODO: remove block-stacking specific stuff
            # from diffusion.datasets.preprocessing import blocks_euler_to_quat, blocks_add_kuka
            # observations = blocks_add_kuka(observations)
            ####

            savepath = os.path.join(self.logdir, f'sample-{self.step}-{i}.png')
            self.renderer.composite(savepath, observations)
