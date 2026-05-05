import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import torch
from torch import nn
import torchdiffeq
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchdyn.core import NeuralODE
from torch.distributions.normal import Normal
import diffuser.utils as utils
import pdb
from .helpers import (
    cosine_beta_schedule,
    extract,
    apply_conditioning,
    Losses,
)

# For NLL
class SimpleWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model  # expects model(x, cond, t)

    def forward(self, x, t):
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        return self.model(x, None, t_batch)

class CFM(nn.Module):
    def __init__(self, model, horizon, observation_dim, action_dim, n_timesteps=1000,
        loss_type='l1', clip_denoised=False, predict_epsilon=True,
        action_weight=1.0, loss_discount=1.0, loss_weights=None,
    ):
        super().__init__()
        self.horizon = horizon
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.transition_dim = observation_dim + action_dim
        self.model = model

        # CFM setting
        sigma = 0.0
        self.FM = ConditionalFlowMatcher(sigma=sigma)
        self.node = NeuralODE(model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)

        # Get loss coefficients and initialize objective
        loss_weights = self.get_loss_weights(action_weight, loss_discount, loss_weights)
        self.loss_fn = Losses[loss_type](loss_weights, self.action_dim)

        # One-shot initialization
        self.one_shot_enabled = False

        # Safety
        self.safety_enabled = False
        self.cbf = None
        self.norm_mins = 0
        self.norm_maxs = 0
        self.safety_type = 'maze_obstacle'
        self.safe1 = 0
        self.safe2 = 0
        self.record_cbf_corrections = False
        self.last_cbf_correction_magnitudes = None

        # Settings for compatibility with diffusion models (Not important for CFM)
        betas = cosine_beta_schedule(n_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
            (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

    def get_loss_weights(self, action_weight, discount, weights_dict):
        '''
            sets loss coefficients for trajectory

            action_weight   : float
                coefficient on first action loss
            discount   : float
                multiplies t^th timestep of trajectory loss by discount**t
            weights_dict    : dict
                { i: c } multiplies dimension i of observation loss by c
        '''
        self.action_weight = action_weight

        dim_weights = torch.ones(self.transition_dim, dtype=torch.float32)

        # set loss coefficients for dimensions of observation
        if weights_dict is None: weights_dict = {}
        for ind, w in weights_dict.items():
            dim_weights[self.action_dim + ind] *= w

        # decay loss with trajectory timestep: discount**t
        discounts = discount ** torch.arange(self.horizon, dtype=torch.float)
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum('h,t->ht', discounts, dim_weights)

        # manually set a0 weight
        loss_weights[0, :self.action_dim] = action_weight
        return loss_weights

    #------------------------------------------ sampling ------------------------------------------#
    @torch.no_grad()
    def conditioned_ode_func_record(self, t, x, cond, trajectory_list):
        """
        ODE vector field function with conditioning applied at each step.

        t (float or tensor): Current time step in the ODE solver.
        x (tensor): Current state.
        cond (dict): Conditioning dictionary used to fix specific time steps or values.
        trajectory_list (list): List to accumulate the trajectory.

        vt (tensor): Vector field output from the model.
        """
        trajectory_list.append(x)  # Append the current state to the trajectory list

        # 1. Apply conditioning to the current state
        x_cond = apply_conditioning(x, cond, self.action_dim)

        # 2. Compute the vector field from the conditioned state
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        vt = self.model(x_cond, None, t_batch)

        return vt

    @torch.no_grad()
    def conditioned_ode_func(self, t, x, cond):
        """
        Computes the ODE vector field with conditioning at each step
        """
        # 1. Apply condition to current state
        x_cond = apply_conditioning(x, cond, self.action_dim)

        # 2. Compute vector field on the conditioned state
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        vt = self.model(x_cond, None, t_batch)

        return vt

    @torch.no_grad()
    def p_sample_loop(self, shape, cond, verbose=True, record_traj=False):
        """
        Generate samples by solving the conditional ODE
        """
        # Initial noise
        x0 = torch.randn(shape).to(self.device)

        # Apply condition to initial state
        x0 = apply_conditioning(x0, cond, self.action_dim)

        # Wrapper function for torchdiffeq.odeint (must accept only t and x as arguments)
        if record_traj:
            trajectory_list = []
            ode_fn = lambda t, x: self.conditioned_ode_func_record(t, x, cond, trajectory_list)
        else:
            ode_fn = lambda t, x: self.conditioned_ode_func(t, x, cond)

        iter_start = time.time()
        # Solve ODE using wrapper
        traj = torchdiffeq.odeint(
            ode_fn,
            x0,
            torch.linspace(0, 1, self.n_timesteps + 1).to(self.device),
            atol=1e-4,
            rtol=1e-4,
            method="euler",
        )
        iter_end = time.time()
        iter_time = iter_end - iter_start

        x1 = traj[-1]
        # Apply condition again at the end (for safety)
        x1 = apply_conditioning(x1, cond, self.action_dim)

        # pdb.set_trace()
        if record_traj:
            trajectory_list.append(x1) # append last step x
            return x1, torch.stack(trajectory_list, dim=1), [iter_time/self.n_timesteps]
        return x1

    @torch.no_grad()
    def p_sample_loop_ode_planning(self, shape, cond, verbose=True, record_traj=False):
        """
        Solve ODE planning with explicit control-corrected RHS (e.g., CBF applied)
        """
        OSI_start = time.time()
        n_timesteps = self.n_timesteps
        pred_n_timesteps = 1  # number of prediction steps
        # ================ Prediction Stage ================
        if self.one_shot_enabled:
            batch_size = len(cond[0])
            x0_1st_phase = torch.randn(shape).to(self.device)
            x0_1st_phase = apply_conditioning(x0_1st_phase, cond, self.action_dim)

            pred_time_list = torch.linspace(0, 1, pred_n_timesteps+1).to(self.device)
            for i in range(pred_n_timesteps):
                t_now = pred_time_list[i]
                dt = 1 / pred_n_timesteps
                v_t = self.model(x0_1st_phase, None, torch.full((batch_size,), t_now, device=x0_1st_phase.device))
                x0_1st_phase = x0_1st_phase + v_t * dt
                x0_1st_phase = apply_conditioning(x0_1st_phase, cond, self.action_dim)
            x0_2nd_phase = x0_1st_phase
        # ================ Correction Stage ================
        else:
            x0_2nd_phase = torch.randn(shape).to(self.device)
        OSI_end = time.time()
        OSI_time = OSI_end - OSI_start

        x0_2nd_phase = apply_conditioning(x0_2nd_phase, cond, self.action_dim)

        T = n_timesteps + 1

        # Adaptive scheduling
        # time_list = self.adaptive_scheduling(T, device=self.device)
        # Uniform scheduling
        time_list = torch.linspace(0, 1, T).to(self.device)  # [0, 1] for uniform scheduling
        # print(f"Adaptive scheduling: {time_list}")

        traj = [x0_2nd_phase]
        self.last_cbf_correction_magnitudes = None
        record_cbf_corrections = getattr(self, 'record_cbf_corrections', False)
        cbf_correction_magnitudes = [] if record_cbf_corrections else None

        iter_time = 0
        z =  2*(n_timesteps+1) / n_timesteps  # for scaling one-shot init velocity
        for i in range(1, T):
            iter_start = time.time()
            # print(f"{i}-th iter / {T} (time: {t_act1 - t_start:.2f}s)", end="\r")
            t_now = time_list[i-1]
            # define dt based on scheduling
            if self.one_shot_enabled:
                # dt = (2/(n_timesteps *(n_timesteps + 1))) * (n_timesteps-(i-1))
                dt = 1/ n_timesteps
                one_minus_t = (n_timesteps - (i-1))/(n_timesteps)
                dt = z*one_minus_t*dt
            else:
                dt = time_list[i] - t_now
            x_now = traj[-1]

            B = x_now.shape[0]
            t_batch = torch.full((B,), t_now, device=x_now.device)
            # Step forward via some base policy (e.g., learned dynamics model)
            u_raw = self.model(x_now, None, t_batch)  # [B, H, D] - same shape as dx/dt

            # CBF correction
            if self.safety_enabled and getattr(self, 'safety_type', None) == 'walker2d_upright':
                x_next_naive = x_now + u_raw * dt
                x_corr = self.apply_walker2d_upright_correction(x_next_naive)
                dx = x_corr - x_now
            elif self.safety_enabled and self.cbf is not None:
                x_next_naive = x_now + u_raw * dt
                x_corr, _ = self.cbf.apply(x_now, x_next_naive, t=t_now)
                if record_cbf_corrections:
                    raw_step = x_next_naive - x_now
                    corrected_step = x_corr - x_now
                    correction = torch.linalg.norm(
                        (corrected_step - raw_step)[..., self.action_dim:self.action_dim + 2],
                        dim=-1,
                    )
                    cbf_correction_magnitudes.append(correction.detach().cpu())
                dx = x_corr - x_now
            else:
                dx = u_raw * dt

            x_next = x_now + dx

            x_next = apply_conditioning(x_next, cond, self.action_dim)

            traj.append(x_next)
            iter_end = time.time()
            iter_time += (iter_end - iter_start)

        traj_tensor = torch.stack(traj, dim=1)  # [T, B, H, D]
        if record_cbf_corrections and cbf_correction_magnitudes:
            self.last_cbf_correction_magnitudes = torch.stack(cbf_correction_magnitudes, dim=0)
        else:
            self.last_cbf_correction_magnitudes = None

        if record_traj:
            return traj_tensor[:,T-1,:,:], traj_tensor, [iter_time/n_timesteps]  # sample, diffusion_paths, avg_iter_time
        else:
            return traj_tensor[:,T-1,:,:]               # just sample

    @torch.no_grad()
    def conditional_sample(self, cond, *args, horizon=None, record_traj=True, **kwargs):
        '''
        conditions : [ (time, state), ... ]
        '''
        # device = self.betas.device
        batch_size = len(cond[0])
        horizon = horizon or self.horizon
        shape = (batch_size, horizon, self.transition_dim)

        # Always use fast manual Euler loop for planning
        # p_sample_loop_ode_planning handles safety_enabled internally
        return self.p_sample_loop_ode_planning(shape, cond, record_traj=record_traj, *args, **kwargs)

    @property
    def device(self):
        """
        Get the device where the model's parameters are allocated
        """
        # Assumes the model's parameters are all on the same device.
        return next(self.parameters()).device

    #------------------------------------------ training ------------------------------------------#

    def loss(self, x, cond):
        x = x.to(self.device)
        batch_size = len(x)

        # t = torch.rand(batch_size, device=x.device)

        x1 = x.to(self.device)
        x0 = torch.randn_like(x1)

        # Generate xt and flow field ut at time t
        t, xt, ut = self.FM.sample_location_and_conditional_flow(x0, x1)

        # Apply condition
        xt = apply_conditioning(xt, cond, self.action_dim)

        # Compute vector field
        vt = self.model(xt, cond, t) # if there are cond, modify None -> cond

        # Compute loss
        loss, info = self.loss_fn(vt, ut)

        return loss, info

    def _apply_conditioning_clone(self, x, conditions):
        x = x.clone()
        for t, val in conditions.items():
            if not torch.is_tensor(val):
                val = torch.tensor(val, dtype=x.dtype, device=x.device)
            val = val.to(device=x.device, dtype=x.dtype)
            if val.dim() == 1:
                val = val.unsqueeze(0).expand(x.shape[0], -1)
            x[:, t, self.action_dim:] = val
        return x

    def _slice_conditions(self, cond, batch_size):
        sliced = {}
        for t, val in cond.items():
            sliced[t] = val[:batch_size] if torch.is_tensor(val) and val.dim() > 1 else val
        return sliced

    def differentiable_euler_sample(self, shape, cond, nfe=16, one_shot=True):
        batch_size = shape[0]
        x = torch.randn(shape, device=self.device)
        x = self._apply_conditioning_clone(x, cond)

        if one_shot:
            t0 = torch.zeros(batch_size, device=x.device)
            v0 = self.model(x, None, t0)
            x = self._apply_conditioning_clone(x + v0, cond)

        traj = [x]
        time_list = torch.linspace(0, 1, nfe + 1, device=x.device)
        z = 2 * (nfe + 1) / nfe
        for i in range(1, nfe + 1):
            t_now = time_list[i - 1]
            t_batch = torch.full((batch_size,), t_now, device=x.device)
            if one_shot:
                one_minus_t = (nfe - (i - 1)) / nfe
                dt = z * one_minus_t / nfe
            else:
                dt = time_list[i] - t_now

            v = self.model(x, None, t_batch)
            x = self._apply_conditioning_clone(x + v * dt, cond)
            traj.append(x)

        return x, torch.stack(traj, dim=1)

    def _observation_norm_stats(self, x):
        norm_mins = getattr(self, 'norm_mins', None)
        norm_maxs = getattr(self, 'norm_maxs', None)
        if norm_mins is None or norm_maxs is None:
            return None, None
        if not torch.is_tensor(norm_mins):
            norm_mins = torch.as_tensor(norm_mins, dtype=x.dtype, device=x.device)
        else:
            norm_mins = norm_mins.to(device=x.device, dtype=x.dtype)
        if not torch.is_tensor(norm_maxs):
            norm_maxs = torch.as_tensor(norm_maxs, dtype=x.dtype, device=x.device)
        else:
            norm_maxs = norm_maxs.to(device=x.device, dtype=x.dtype)
        return norm_mins, norm_maxs

    def unnormalize_observations_torch(self, obs_norm):
        norm_mins, norm_maxs = self._observation_norm_stats(obs_norm)
        if norm_mins is None or norm_maxs is None:
            raise RuntimeError('Observation normalizer stats are required for non-maze safety.')
        obs_01 = (obs_norm + 1.0) / 2.0
        return obs_01 * (norm_maxs - norm_mins) + norm_mins

    def _normalize_observation_value(self, value, obs_index, dtype, device):
        norm_mins, norm_maxs = self._observation_norm_stats(torch.empty((), dtype=dtype, device=device))
        if norm_mins is None or norm_maxs is None:
            raise RuntimeError('Observation normalizer stats are required for Walker2D safety.')
        value = torch.as_tensor(value, dtype=dtype, device=device)
        return 2.0 * (value - norm_mins[obs_index]) / (norm_maxs[obs_index] - norm_mins[obs_index]) - 1.0

    def apply_walker2d_upright_correction(self, x_next):
        corrected = x_next.clone()
        obs = corrected[..., self.action_dim:]

        h_low = self._normalize_observation_value(0.8, 0, obs.dtype, obs.device)
        h_high = self._normalize_observation_value(2.0, 0, obs.dtype, obs.device)
        a_low = self._normalize_observation_value(-1.0, 1, obs.dtype, obs.device)
        a_high = self._normalize_observation_value(1.0, 1, obs.dtype, obs.device)

        obs[..., 0] = obs[..., 0].clamp(min=h_low, max=h_high)
        obs[..., 1] = obs[..., 1].clamp(min=a_low, max=a_high)
        corrected[..., self.action_dim:] = obs
        return corrected

    def walker2d_upright_barriers(self, x):
        obs_norm = x[:, :, self.action_dim:]
        obs = self.unnormalize_observations_torch(obs_norm)
        height = obs[:, :, 0]
        angle = obs[:, :, 1]
        margins = torch.stack([
            height - 0.8,
            2.0 - height,
            angle + 1.0,
            1.0 - angle,
        ], dim=-1)
        return margins.min(dim=1).values

    def trajectory_barriers(self, x):
        safety_type = getattr(self, 'safety_type', 'maze_obstacle')
        if safety_type == 'walker2d_upright':
            return self.walker2d_upright_barriers(x)

        if getattr(self, 'cbf', None) is None:
            return x.new_zeros((x.shape[0], 0))

        pos_y = x[:, :, self.action_dim]
        pos_x = x[:, :, self.action_dim + 1]
        barrier_mins = []

        for obs in self.cbf.obstacles:
            center = obs['center']
            order = obs['order']
            off_y = 2 * (center[1] - 0.5 - self.cbf.norm_mins[0]) / (self.cbf.norm_maxs[0] - self.cbf.norm_mins[0]) - 1
            off_x = 2 * (center[0] - 0.5 - self.cbf.norm_mins[1]) / (self.cbf.norm_maxs[1] - self.cbf.norm_mins[1]) - 1

            dy = (pos_y - off_y) / self.cbf.yr
            dx = (pos_x - off_x) / self.cbf.xr
            barrier = dy**order + dx**order - 1.0
            barrier_mins.append(barrier.min(dim=1).values)

        return torch.stack(barrier_mins, dim=1)

    def trajectory_safety_loss(
        self,
        x,
        cond,
        safety_batch_size=4,
        safety_nfe=16,
        barrier_margin=0.02,
        trap_threshold=0.18,
        barrier_weight=1.0,
        trap_weight=10.0,
        smooth_weight=0.05,
        one_shot=True,
    ):
        x = x.to(self.device)
        batch_size = min(int(safety_batch_size), x.shape[0])
        x_ref = x[:batch_size]
        cond = self._slice_conditions(cond, batch_size)

        sample, _ = self.differentiable_euler_sample(
            x_ref.shape,
            cond,
            nfe=int(safety_nfe),
            one_shot=one_shot,
        )

        barrier_mins = self.trajectory_barriers(sample)
        if barrier_mins.numel() == 0:
            barrier_loss = sample.sum() * 0.0
        else:
            barrier_loss = torch.clamp(barrier_margin - barrier_mins, min=0.0).pow(2).mean()

        safety_type = getattr(self, 'safety_type', 'maze_obstacle')
        if safety_type == 'walker2d_upright':
            pos = sample[:, :, self.action_dim:]
        else:
            pos = sample[:, :, self.action_dim:self.action_dim + 2]
        distances = torch.linalg.norm(pos[:, 1:] - pos[:, :-1], dim=-1)
        trap_loss = torch.clamp(distances - trap_threshold, min=0.0).pow(2).mean()

        if pos.shape[1] < 3:
            smooth_loss = sample.sum() * 0.0
        else:
            second_diff = pos[:, 2:] - 2.0 * pos[:, 1:-1] + pos[:, :-2]
            smooth_loss = second_diff.pow(2).sum(dim=-1).mean()

        total = (
            barrier_weight * barrier_loss
            + trap_weight * trap_loss
            + smooth_weight * smooth_loss
        )

        info = {
            'loss_barrier': barrier_loss.detach(),
            'loss_trap': trap_loss.detach(),
            'loss_smooth': smooth_loss.detach(),
            'bs_min': barrier_mins.min().detach() if barrier_mins.numel() else sample.new_tensor(0.0),
        }
        return total, info

    def cbf_penalty_loss(self, x, cond, alpha_cbf=1.0, cbf_raw_cap=50.0):
        x1 = x.to(self.device)
        x0 = torch.randn_like(x1)
        t, xt, ut = self.FM.sample_location_and_conditional_flow(x0, x1)
        xt = apply_conditioning(xt, cond, self.action_dim)
        vt = self.model(xt, cond, t)

        violation_sum = torch.tensor(0.0, device=self.device)

        if getattr(self, 'cbf', None) is not None:
            B, H, D = xt.shape
            xt_flat = xt.reshape(-1, D)
            vt_flat = vt.reshape(-1, D)

            xr = self.cbf.xr
            yr = self.cbf.yr
            for obs in self.cbf.obstacles:
                cx, cy = obs['center']
                order = obs['order']
                off_x = 2 * (cx - 0.5 - self.cbf.norm_mins[1]) / (self.cbf.norm_maxs[1] - self.cbf.norm_mins[1]) - 1
                off_y = 2 * (cy - 0.5 - self.cbf.norm_mins[0]) / (self.cbf.norm_maxs[0] - self.cbf.norm_mins[0]) - 1

                dx = (xt_flat[:, 3:4] - off_x) / xr
                dy = (xt_flat[:, 2:3] - off_y) / yr

                # In diffuser formulation, b > 0 is safe outside the obstacle.
                b = dy**order + dx**order - 1.0

                # The custom user algorithm defines h <= 0 as safe. So h_user = -b
                h_user = -b

                # grad_h_user
                grad_x = -order * dx**(order-1) / xr
                grad_y = -order * dy**(order-1) / yr

                vt_x = vt_flat[:, 3:4]
                vt_y = vt_flat[:, 2:3]

                drift = grad_x * vt_x + grad_y * vt_y

                raw = drift - alpha_cbf * h_user
                violation = torch.clamp(raw, min=0.0, max=cbf_raw_cap)
                violation_sum = violation_sum + (violation ** 2).mean()

        return violation_sum

    # wthout segementing
    def forward(self, cond, n_diffusion_steps, *args, **kwargs):
        self.n_timesteps = int(n_diffusion_steps)  # sphagetti code but quick fix

        x1, traj, iter_per_time =  self.conditional_sample(cond=cond, *args, **kwargs)

        safe_l, cbf_warn = self.cbf.cbf_nv(x1)

        return x1, traj, iter_per_time
