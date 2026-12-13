import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gtsophy_sac.assist_wheels import linear_schedule
from gtsophy_sac.config import GTSophyConfig
from gtsophy_sac.model import quantile_huber_loss
from gtsophy_sac.vision_model import (
    FeatureRecurrentVisionActor,
    FrozenSoloResidualVisionActor,
    VisionActor,
    AsymmetricTwinQuantileCritic,
)


def vision_config_from_state_checkpoint(path, **overrides):
    """Build a vision config compatible with a state QR-SAC checkpoint critic."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    snapshot = dict(ckpt.get('config_snapshot', {}) or {})
    kwargs = {
        'vision_critic_obs_dim': int(snapshot.get('obs_dim', GTSophyConfig.vision_critic_obs_dim)),
        'hidden_dim': int(snapshot.get('hidden_dim', GTSophyConfig.hidden_dim)),
        'num_hidden_layers': int(
            snapshot.get('num_hidden_layers', GTSophyConfig.num_hidden_layers)
        ),
        'num_quantiles': int(snapshot.get('num_quantiles') or GTSophyConfig.num_quantiles),
        'critic_layernorm': bool(
            snapshot.get('critic_layernorm', GTSophyConfig.critic_layernorm)
        ),
        'action_dim': int(snapshot.get('action_dim', GTSophyConfig.action_dim)),
        'alpha_auto': bool(snapshot.get('alpha_auto', GTSophyConfig.alpha_auto)),
        'alpha_fixed': float(snapshot.get('alpha_fixed', GTSophyConfig.alpha_fixed) or GTSophyConfig.alpha_fixed),
        'sim_fps': int(snapshot.get('sim_fps', GTSophyConfig.sim_fps) or GTSophyConfig.sim_fps),
        'use_delta_steer': bool(
            snapshot.get('use_delta_steer', GTSophyConfig.use_delta_steer)
        ),
        'delta_steer_scale': float(
            snapshot.get('delta_steer_scale', GTSophyConfig.delta_steer_scale)
            or GTSophyConfig.delta_steer_scale
        ),
    }
    kwargs.update(overrides)
    return GTSophyConfig(**kwargs)


class VisionQRSACAgent:
    """Asymmetric vision QR-SAC agent.

    Actor:
        Cam1 RGB + deploy-safe ego proprio.
    Critic:
        Privileged numeric state observation + action.
    """

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        device='cuda',
        actor=None,
    ):
        self.device = device
        self.config = config
        self.actor_proprio_dim = actor_proprio_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.num_quantiles = config.num_quantiles

        num_layers = getattr(config, 'num_hidden_layers', 4)
        weight_init = getattr(config, 'weight_init', 'orthogonal')
        critic_layernorm = getattr(config, 'critic_layernorm', False)

        if actor is None:
            feature_input_dim = int(
                getattr(config, 'vision_feature_input_dim', 0) or 0)
            encoder_kind = str(
                getattr(config, 'vision_encoder', 'small_cnn') or 'small_cnn'
            ).lower()
            if feature_input_dim > 0 or encoder_kind in {
                'feature', 'dinov3_feature', 'region_token',
            }:
                if feature_input_dim <= 0:
                    raise ValueError(
                        'feature vision encoder requires vision_feature_input_dim > 0')
                actor = FeatureRecurrentVisionActor(
                    feature_input_dim=feature_input_dim,
                    proprio_dim=actor_proprio_dim,
                    action_dim=action_dim,
                    image_feat_dim=getattr(config, 'vision_image_feat_dim', 512),
                    proprio_hidden_dim=getattr(config, 'vision_proprio_hidden_dim', 128),
                    proprio_feat_dim=getattr(config, 'vision_proprio_hidden_dim', 128),
                    fusion_hidden_dim=getattr(config, 'vision_fusion_hidden_dim', 512),
                    gru_hidden_dim=getattr(config, 'vision_gru_hidden_dim', 512),
                    hidden_dim=config.hidden_dim,
                    num_layers=num_layers,
                    weight_init=weight_init,
                    freeze_encoder=getattr(config, 'vision_freeze_encoder', False),
                )
            else:
                actor = VisionActor(
                    proprio_dim=actor_proprio_dim,
                    action_dim=action_dim,
                    image_channels=getattr(config, 'vision_image_channels', 3),
                    image_feat_dim=getattr(config, 'vision_image_feat_dim', 512),
                    proprio_hidden_dim=getattr(config, 'vision_proprio_hidden_dim', 128),
                    proprio_feat_dim=getattr(config, 'vision_proprio_hidden_dim', 128),
                    fusion_hidden_dim=getattr(config, 'vision_fusion_hidden_dim', 512),
                    gru_hidden_dim=getattr(config, 'vision_gru_hidden_dim', 512),
                    hidden_dim=config.hidden_dim,
                    num_layers=num_layers,
                    weight_init=weight_init,
                    freeze_encoder=getattr(config, 'vision_freeze_encoder', False),
                )
        self.actor = actor.to(device)
        self.critic = AsymmetricTwinQuantileCritic(
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_quantiles=config.num_quantiles,
            num_layers=num_layers,
            weight_init=weight_init,
            use_layernorm=critic_layernorm,
        ).to(device)
        self.critic_target = AsymmetricTwinQuantileCritic(
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_quantiles=config.num_quantiles,
            num_layers=num_layers,
            weight_init=weight_init,
            use_layernorm=critic_layernorm,
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.requires_grad_(False)

        self.alpha_auto = getattr(config, 'alpha_auto', False)
        if self.alpha_auto:
            _alpha_init = getattr(config, 'alpha_init', None) or 0.1
            self.log_alpha = torch.tensor(
                [math.log(_alpha_init)], requires_grad=True, device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(config.alpha_min)
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_lr)
        else:
            fixed_val = getattr(config, 'alpha_fixed', 0.01)
            self.log_alpha = torch.tensor([math.log(fixed_val)], device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(fixed_val)
            self.alpha_optimizer = None

        self.actor_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=config.actor_lr)
        self.actor_bc_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=getattr(config, 'vision_bc_lr', config.actor_lr))
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr)
        self._update_count = 0
        self._global_step = 0

        # Optional frozen DINOv3 encoder. When enabled the agent forwards
        # camera frames to 768-d features (CLS+patch_avg) before the actor.
        self._dinov3 = None
        self._dinov3_image_size = 0
        if getattr(config, 'vision_use_dinov3', False):
            self._dinov3_image_size = int(
                getattr(config, 'vision_dinov3_image_size', 384))
            weights = getattr(config, 'vision_dinov3_weights', '') or ''
            self._load_dinov3(weights)

    def _residual_actor_updates_enabled(self):
        if not getattr(self.config, 'vision_frozen_solo_residual', False):
            return True
        start = int(getattr(self.config, 'vision_residual_actor_start_steps', 0) or 0)
        return int(self._global_step) >= start

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def set_global_step(self, step):
        self._global_step = int(step)

    def _distill_weight(self) -> float:
        start = float(getattr(self.config, 'assist_wheels_distill_weight', 0.0))
        if start <= 0.0:
            return 0.0
        end = float(getattr(self.config, 'assist_wheels_distill_min_weight', 0.0))
        decay_steps = int(getattr(self.config, 'assist_wheels_distill_decay_steps', 0))
        return linear_schedule(self._global_step, start, end, decay_steps)

    def _launch_bc_weight(self) -> float:
        start = float(getattr(self.config, 'launch_bc_weight', 0.0))
        if start <= 0.0:
            return 0.0
        end = float(getattr(self.config, 'launch_bc_min_weight', 0.0))
        decay_steps = int(getattr(self.config, 'launch_bc_decay_steps', 0))
        return linear_schedule(self._global_step, start, end, decay_steps)

    def _teacher_bc_loss(self, pred_action, teacher_action, mask=None):
        if teacher_action is None:
            return pred_action.new_tensor(0.0), 0
        valid = torch.isfinite(teacher_action).all(dim=-1)
        if mask is not None:
            valid = valid & (mask.reshape(-1) > 0.5)
        if not bool(valid.any()):
            return pred_action.new_tensor(0.0), 0
        return F.mse_loss(pred_action[valid], teacher_action[valid]), int(valid.sum().item())

    def _load_dinov3(self, weights_path):
        if not weights_path:
            raise ValueError(
                'vision_use_dinov3=True requires vision_dinov3_weights')
        print(f'[DINOv3] loading hub model + weights from {weights_path} ...',
              flush=True)
        model = torch.hub.load(
            'facebookresearch/dinov3', 'dinov3_vits16',
            source='github', pretrained=False, trust_repo=True)
        sd = torch.load(weights_path, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print(f'[DINOv3] WARNING missing keys: {missing}')
        if unexpected:
            print(f'[DINOv3] WARNING unexpected keys: {unexpected}')
        model.eval().to(self.device).to(torch.bfloat16)
        for p in model.parameters():
            p.requires_grad_(False)
        self._dinov3 = model
        self._imagenet_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device,
            dtype=torch.bfloat16).view(1, 3, 1, 1)
        self._imagenet_std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device,
            dtype=torch.bfloat16).view(1, 3, 1, 1)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f'[DINOv3] loaded ({n_params:.1f}M params, '
              f'image_size={self._dinov3_image_size})', flush=True)

    @torch.inference_mode()
    def compute_image_features(self, image_batch):
        """Encode raw camera frames through frozen DINOv3 → (B, 768) float32.

        Accepts numpy or tensor in (B, C, H, W) or (B, H, W, C); uint8 or float.
        Returns numpy (B, 768) float32 (CLS ⊕ patch_avg, ImageNet-normalized).
        """
        if self._dinov3 is None:
            raise RuntimeError('DINOv3 not loaded; set vision_use_dinov3=True')
        x = image_batch
        return_numpy = isinstance(x, np.ndarray)
        if return_numpy:
            x = torch.from_numpy(x)
        x = x.to(self.device, non_blocking=True)
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        elif x.dtype != torch.float32:
            x = x.float()
        # normalize layout to (B, 3, H, W)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        # resize to DINOv3 input size
        size = self._dinov3_image_size
        if x.shape[-1] != size or x.shape[-2] != size:
            x = torch.nn.functional.interpolate(
                x, size=(size, size), mode='bilinear', align_corners=False)
        x = x.to(torch.bfloat16)
        x = (x - self._imagenet_mean) / self._imagenet_std
        out = self._dinov3.forward_features(x)
        cls = out['x_norm_clstoken']
        patch_avg = out['x_norm_patchtokens'].mean(dim=1)
        feat = torch.cat([cls, patch_avg], dim=-1).to(torch.float32)
        if return_numpy:
            return feat.cpu().numpy()
        return feat

    def _image_batch_to_tensor(self, array):
        if torch.is_tensor(array):
            tensor = array
            if tensor.dtype == torch.uint8:
                return tensor.to(self.device, non_blocking=True).float().div_(255.0)
            return tensor.to(self.device, non_blocking=True).float()
        tensor = torch.from_numpy(array)
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(self.device, non_blocking=True).float().div_(255.0)
        else:
            tensor = tensor.to(self.device, non_blocking=True).float()
        return tensor

    def _numeric_batch_to_tensor(self, array):
        if torch.is_tensor(array):
            return array.to(self.device, non_blocking=True).float()
        return torch.from_numpy(array).to(self.device, non_blocking=True).float()

    @torch.no_grad()
    def select_action_batch(self, actor_image_batch, actor_proprio_batch, deterministic=False):
        img_t = self._image_batch_to_tensor(actor_image_batch)
        prop_t = self._numeric_batch_to_tensor(actor_proprio_batch)
        actions, _, _, _, aux = self.actor(img_t, prop_t, deterministic=deterministic)
        self.last_actor_aux = aux
        if os.environ.get('MORAI_DEBUG_VISION_GATE', ''):
            count = int(getattr(self, '_debug_select_count', 0)) + 1
            self._debug_select_count = count
            try:
                interval = max(1, int(os.environ.get('MORAI_DEBUG_VISION_GATE_INTERVAL', '1')))
            except ValueError:
                interval = 1
            if count % interval == 0 and isinstance(aux, dict) and 'gate' in aux:
                def _mean_pair(name):
                    value = aux.get(name)
                    if value is None:
                        return None
                    flat = value.detach().float().reshape(-1, value.shape[-1])
                    return flat.mean(dim=0).cpu().numpy()

                gate = _mean_pair('gate')
                base = _mean_pair('base_action')
                corr = _mean_pair('correction')
                residual = _mean_pair('residual_action')
                act = actions.detach().float().reshape(-1, actions.shape[-1]).mean(dim=0).cpu().numpy()
                print(
                    '[VisionGate] '
                    f'select={count} '
                    f'gate=[{gate[0]:+.3f},{gate[1]:+.3f}] '
                    f'base=[{base[0]:+.3f},{base[1]:+.3f}] '
                    f'residual=[{residual[0]:+.3f},{residual[1]:+.3f}] '
                    f'corr=[{corr[0]:+.3f},{corr[1]:+.3f}] '
                    f'action=[{act[0]:+.3f},{act[1]:+.3f}]',
                    flush=True,
                )
        return actions.cpu().numpy()

    def bc_update(self, batch):
        """Behavior-cloning update for dataset pretraining.

        Accepted keys:
        - single step: actor_image, actor_proprio, action or teacher_action
        - sequence: images, proprios, actions or teacher_actions, optional mask

        The loss is on tanh(mean), i.e. deterministic actor output in the same
        action space as the state teacher labels.
        """
        if 'images' in batch:
            image = self._image_batch_to_tensor(batch['images'])
            proprio = self._numeric_batch_to_tensor(batch['proprios'])
            target_key = 'teacher_actions' if 'teacher_actions' in batch else 'actions'
            target = self._numeric_batch_to_tensor(batch[target_key])
            mask = batch.get('mask')
            mask_t = None if mask is None else self._numeric_batch_to_tensor(mask).unsqueeze(-1)
        else:
            image = self._image_batch_to_tensor(batch['actor_image'])
            proprio = self._numeric_batch_to_tensor(batch['actor_proprio'])
            target_key = 'teacher_action' if 'teacher_action' in batch else 'action'
            target = self._numeric_batch_to_tensor(batch[target_key])
            mask_t = None

        pred, _, _, _, _ = self.actor(image, proprio, deterministic=True)
        sq_err = (pred - target).pow(2)
        if mask_t is not None:
            denom = mask_t.sum().clamp_min(1.0) * sq_err.shape[-1]
            loss = (sq_err * mask_t).sum() / denom
        else:
            loss = sq_err.mean()

        self.actor_bc_optimizer.zero_grad()
        loss.backward()
        grad_norm = 0.0
        grad_clip = getattr(self.config, 'vision_bc_grad_clip', 0.0)
        if grad_clip and grad_clip > 0:
            grad_norm = nn.utils.clip_grad_norm_(
                [p for p in self.actor.parameters() if p.requires_grad],
                grad_clip,
            ).item()
        self.actor_bc_optimizer.step()

        with torch.no_grad():
            err = pred - target
            metrics = {
                'bc_loss': float(loss.item()),
                'bc_action_mse': float(sq_err.mean().item()),
                'bc_action_l1': float(err.abs().mean().item()),
                'bc_grad_norm': float(grad_norm),
            }
            if target.shape[-1] >= 1:
                metrics['bc_steer_mse'] = float(sq_err[..., 0].mean().item())
            if target.shape[-1] >= 2:
                metrics['bc_accel_mse'] = float(sq_err[..., 1].mean().item())
        return metrics

    def load_state_critic(self, path, load_target=True, load_alpha=True, strict=True):
        """Load privileged QR critic weights from a state QR-SAC checkpoint.

        This is intended for online RL after BC pretraining: actor stays vision,
        critic can start from the state teacher critic when dimensions match.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        missing, unexpected = self.critic.load_state_dict(
            ckpt['critic'], strict=strict)
        target_state = ckpt.get('critic_target', ckpt['critic'])
        if load_target:
            self.critic_target.load_state_dict(target_state, strict=strict)
        else:
            self.critic_target.load_state_dict(self.critic.state_dict())
        if load_alpha and 'log_alpha' in ckpt:
            self.log_alpha.data.copy_(ckpt['log_alpha'].to(self.device))
        return {
            'missing_keys': list(missing),
            'unexpected_keys': list(unexpected),
            'critic_obs_dim': self.critic_obs_dim,
            'checkpoint_config': ckpt.get('config_snapshot', {}),
        }

    def update(self, batch):
        """Update from trajectory batch (B, T, ...) with burn-in.

        Accepts both legacy single-step batch (keys: actor_image, next_actor_image, ...)
        and trajectory batch (keys: images, n_step_rewards, n_step_gamma, ...).
        """
        if 'images' in batch:
            return self._update_sequence(batch)
        return self._update_single(batch)

    def _update_single(self, batch):
        """Legacy single-step update for backward compatibility."""
        actor_image = self._image_batch_to_tensor(batch['actor_image'])
        actor_proprio = self._numeric_batch_to_tensor(batch['actor_proprio'])
        critic_obs = self._numeric_batch_to_tensor(batch['critic_obs'])
        action = self._numeric_batch_to_tensor(batch['action'])
        teacher_action = None
        if batch.get('teacher_action') is not None:
            teacher_action = self._numeric_batch_to_tensor(batch['teacher_action'])
        launch_bc_mask = None
        if batch.get('launch_bc_mask') is not None:
            launch_bc_mask = self._numeric_batch_to_tensor(batch['launch_bc_mask'])
        reward = self._numeric_batch_to_tensor(batch['reward']).unsqueeze(-1)
        next_actor_image = self._image_batch_to_tensor(batch['next_actor_image'])
        next_actor_proprio = self._numeric_batch_to_tensor(batch['next_actor_proprio'])
        next_critic_obs = self._numeric_batch_to_tensor(batch['next_critic_obs'])
        done = self._numeric_batch_to_tensor(batch['done']).unsqueeze(-1)
        gamma_n = self._numeric_batch_to_tensor(batch['gamma_n']).unsqueeze(-1)

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_log_prob, _, _, _ = self.actor(
                next_actor_image, next_actor_proprio)
            tq1, tq2 = self.critic_target(next_critic_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )

        q1_quantiles, q2_quantiles = self.critic(critic_obs, action)
        critic_loss1 = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa)
        critic_loss2 = quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa)
        critic_loss = critic_loss1 + critic_loss2

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            'critic_loss': critic_loss.item(),
            'q1_mean': q1_quantiles.mean().item(),
            'q2_mean': q2_quantiles.mean().item(),
            'critic_grad_norm': critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            if not self._residual_actor_updates_enabled():
                metrics.update({
                    'actor_frozen': 1.0,
                    'alpha': self.log_alpha.exp().item(),
                })
                self._soft_update()
                return metrics
            new_action, log_prob, _, _, actor_aux = self.actor(actor_image, actor_proprio)
            q1_new, q2_new = self.critic(critic_obs, new_action)
            q_new = torch.min(q1_new.mean(dim=-1, keepdim=True),
                              q2_new.mean(dim=-1, keepdim=True))
            actor_loss = (alpha * log_prob - q_new).mean()
            bc_action, _, _, _, _ = self.actor(
                actor_image, actor_proprio, deterministic=True)
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_bc_loss(
                bc_action, teacher_action)
            launch_bc_weight = self._launch_bc_weight()
            launch_bc_loss, launch_bc_count = self._teacher_bc_loss(
                bc_action, teacher_action, launch_bc_mask)
            actor_loss = (
                actor_loss
                + distill_weight * distill_loss
                + launch_bc_weight * launch_bc_loss
            )
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            if getattr(self.config, 'actor_grad_clip', 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.actor_grad_clip).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(
                    self.log_alpha.exp() * (log_prob.detach() + self.target_entropy)
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics['alpha_loss'] = alpha_loss.item()

            metrics.update({
                'actor_loss': actor_loss.item(),
                'alpha': self.log_alpha.exp().item(),
                'log_prob': log_prob.mean().item(),
                'actor_grad_norm': actor_grad_norm,
                'distill_loss': distill_loss.item(),
                'distill_weight': distill_weight,
                'distill_samples': float(distill_count),
                'launch_bc_loss': launch_bc_loss.item(),
                'launch_bc_weight': launch_bc_weight,
                'launch_bc_samples': float(launch_bc_count),
            })
            self._add_actor_aux_metrics(metrics, actor_aux)
            self._soft_update()

        return metrics

    def _update_sequence(self, batch, burn_in=None):
        """Sequence update: (B, T, ...) with GRU burn-in + N-step targets.

        Steps 0..burn_in-1: GRU warm-up only (no gradient on loss).
        Steps burn_in..T-1: compute critic/actor loss.
        """
        if burn_in is None:
            burn_in = batch.get('burn_in', 16)

        # Full sequence tensors (B, T, ...)
        images = self._image_batch_to_tensor(batch['images'])         # (B, T, C, H, W)
        proprios = self._numeric_batch_to_tensor(batch['proprios'])   # (B, T, P)
        critic_obs = self._numeric_batch_to_tensor(batch['critic_obs'])  # (B, T, D)
        actions = self._numeric_batch_to_tensor(batch['actions'])     # (B, T, A)
        teacher_actions = None
        if batch.get('teacher_actions') is not None:
            teacher_actions = self._numeric_batch_to_tensor(batch['teacher_actions'])
        launch_bc_mask = None
        if batch.get('launch_bc_mask') is not None:
            launch_bc_mask = self._numeric_batch_to_tensor(batch['launch_bc_mask'])

        # N-step targets for training window
        n_rewards = self._numeric_batch_to_tensor(batch['n_step_rewards'])  # (B, T)
        n_gamma = self._numeric_batch_to_tensor(batch['n_step_gamma'])      # (B, T)
        dones = self._numeric_batch_to_tensor(batch['dones'])               # (B, T)
        next_critic = self._numeric_batch_to_tensor(batch['n_step_next_critic'])  # (B, T, D)
        next_proprio = self._numeric_batch_to_tensor(batch['n_step_next_proprio'])  # (B, T, P)
        next_image = self._image_batch_to_tensor(batch['n_step_next_image'])  # (B, T, C, H, W)

        B, T = images.shape[:2]
        train_slice = slice(burn_in, T)
        Tt = T - burn_in  # training steps

        alpha = self.log_alpha.exp().detach()

        # ── Critic update ──
        # Flatten training window for critic (critic is non-recurrent)
        train_critic_obs = critic_obs[:, train_slice].reshape(B * Tt, -1)
        train_actions = actions[:, train_slice].reshape(B * Tt, -1)
        train_n_rewards = n_rewards[:, train_slice].reshape(B * Tt, 1)
        train_n_gamma = n_gamma[:, train_slice].reshape(B * Tt, 1)
        train_dones = dones[:, train_slice].reshape(B * Tt, 1)
        train_next_critic = next_critic[:, train_slice].reshape(B * Tt, -1)
        train_next_proprio = next_proprio[:, train_slice].reshape(B * Tt, -1)
        train_next_image = next_image[:, train_slice].reshape(B * Tt, *images.shape[2:])

        with torch.no_grad():
            # Run actor on full sequence to get per-step GRU hidden states
            _, _, _, _, all_gru_states = self.actor(images, proprios, hidden=None)
            # all_gru_states: (B, T, gru_dim) — hidden at each step
            # Extract hidden at each training position as context for next-state eval
            if torch.is_tensor(all_gru_states):
                train_hiddens = all_gru_states[:, train_slice]  # (B, Tt, gru_dim)
                train_hiddens = train_hiddens.reshape(B * Tt, -1).unsqueeze(0).contiguous()
            else:
                train_hiddens = None
            # (1, B*Tt, gru_dim) — one hidden per next-state sample
            next_action, next_log_prob, _, _, _ = self.actor(
                train_next_image, train_next_proprio, hidden=train_hiddens)
            tq1, tq2 = self.critic_target(train_next_critic, next_action)
            target_q = torch.min(tq1, tq2)
            target_q = train_n_rewards + train_n_gamma * (1 - train_dones) * (
                target_q - alpha * next_log_prob)

        q1, q2 = self.critic(train_critic_obs, train_actions)
        critic_loss = (
            quantile_huber_loss(q1, target_q, self.critic.taus, self.config.kappa) +
            quantile_huber_loss(q2, target_q, self.critic.taus, self.config.kappa))

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            'critic_loss': critic_loss.item(),
            'q1_mean': q1.mean().item(),
            'q2_mean': q2.mean().item(),
            'critic_grad_norm': critic_grad_norm,
        }

        # ── Actor update (with GRU burn-in) ──
        if self._update_count % self.config.policy_freq == 0:
            if not self._residual_actor_updates_enabled():
                metrics.update({
                    'actor_frozen': 1.0,
                    'alpha': self.log_alpha.exp().item(),
                })
                self._soft_update()
                return metrics
            # Run actor on full sequence to warm up GRU
            all_actions, all_log_probs, _, _, actor_aux = self.actor(images, proprios)

            # Use only training window for loss
            train_new_actions = all_actions[:, train_slice].reshape(B * Tt, -1)
            train_log_probs = all_log_probs[:, train_slice].reshape(B * Tt, -1)
            train_teacher = None
            if teacher_actions is not None:
                train_teacher = teacher_actions[:, train_slice].reshape(B * Tt, -1)
            train_launch_mask = None
            if launch_bc_mask is not None:
                train_launch_mask = launch_bc_mask[:, train_slice].reshape(B * Tt)

            q1_new, q2_new = self.critic(train_critic_obs, train_new_actions)
            q_new = torch.min(q1_new.mean(dim=-1, keepdim=True),
                              q2_new.mean(dim=-1, keepdim=True))
            actor_loss = (alpha * train_log_probs - q_new).mean()
            all_bc_actions, _, _, _, _ = self.actor(
                images, proprios, deterministic=True)
            train_bc_actions = all_bc_actions[:, train_slice].reshape(B * Tt, -1)
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_bc_loss(
                train_bc_actions, train_teacher)
            launch_bc_weight = self._launch_bc_weight()
            launch_bc_loss, launch_bc_count = self._teacher_bc_loss(
                train_bc_actions, train_teacher, train_launch_mask)
            actor_loss = (
                actor_loss
                + distill_weight * distill_loss
                + launch_bc_weight * launch_bc_loss
            )

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            if getattr(self.config, 'actor_grad_clip', 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.actor_grad_clip).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(
                    self.log_alpha.exp() * (
                        train_log_probs.detach() + self.target_entropy)
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics['alpha_loss'] = alpha_loss.item()

            metrics.update({
                'actor_loss': actor_loss.item(),
                'alpha': self.log_alpha.exp().item(),
                'log_prob': train_log_probs.mean().item(),
                'actor_grad_norm': actor_grad_norm,
                'distill_loss': distill_loss.item(),
                'distill_weight': distill_weight,
                'distill_samples': float(distill_count),
                'launch_bc_loss': launch_bc_loss.item(),
                'launch_bc_weight': launch_bc_weight,
                'launch_bc_samples': float(launch_bc_count),
            })
            self._add_actor_aux_metrics(metrics, actor_aux, time_slice=train_slice)
            self._soft_update()

        return metrics

    def _add_actor_aux_metrics(self, metrics, actor_aux, time_slice=None):
        if not isinstance(actor_aux, dict):
            return
        gate = actor_aux.get('gate')
        residual = actor_aux.get('residual_action')
        base_action = actor_aux.get('base_action')
        with torch.no_grad():
            if torch.is_tensor(gate):
                gate_view = gate[:, time_slice] if time_slice is not None and gate.ndim == 3 else gate
                metrics['vision_gate_mean'] = gate_view.mean().item()
                metrics['vision_gate_max'] = gate_view.max().item()
            if torch.is_tensor(residual):
                res_view = (
                    residual[:, time_slice]
                    if time_slice is not None and residual.ndim == 3
                    else residual
                )
                metrics['vision_residual_abs_mean'] = res_view.abs().mean().item()
            if torch.is_tensor(base_action):
                base_view = (
                    base_action[:, time_slice]
                    if time_slice is not None and base_action.ndim == 3
                    else base_action
                )
                metrics['vision_base_action_abs_mean'] = base_view.abs().mean().item()

    def _soft_update(self):
        tau = self.config.tau
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.mul_(1.0 - tau).add_(tau * param.data)

    def reinitialize(self):
        """Reinitialize all network weights (Nikishin et al. primacy bias fix).

        Keeps replay buffer and alpha, resets actor/critic/target weights + optimizers.
        Call when replay buffer is full to shed early-data overfitting.
        """
        # Re-init actor. Residual actors have their own conservative init that
        # preserves the frozen solo policy and closes the gate again.
        if hasattr(self.actor, '_init_trainable'):
            self.actor._init_trainable(getattr(self.config, 'weight_init', 'orthogonal'))
        else:
            for m in self.actor.modules():
                direct_params = list(m.parameters(recurse=False))
                if direct_params and not any(p.requires_grad for p in direct_params):
                    continue
                if isinstance(m, (nn.Linear, nn.Conv2d)):
                    nn.init.orthogonal_(m.weight, gain=1.0)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.GRU):
                    for name, param in m.named_parameters():
                        if 'weight' in name:
                            nn.init.orthogonal_(param)
                        elif 'bias' in name:
                            nn.init.zeros_(param)

        # Re-init critic + sync target
        for m in self.critic.modules():
            if isinstance(m, (nn.Linear,)):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Reset optimizers (fresh momentum)
        self.actor_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=self.config.actor_lr)
        self.actor_bc_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=getattr(self.config, 'vision_bc_lr', self.config.actor_lr))
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_lr)
        if self.alpha_auto and self.alpha_optimizer is not None:
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=self.config.alpha_lr)

        self._update_count = 0
        print('[Agent] Network reinitialized (primacy bias fix)', flush=True)

    def save(self, path, extra=None):
        state = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'actor_bc_optimizer': self.actor_bc_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'update_count': self._update_count,
            'global_step': self._global_step,
            'config_snapshot': {
                'actor_proprio_dim': self.actor_proprio_dim,
                'critic_obs_dim': self.critic_obs_dim,
                'action_dim': self.action_dim,
                'vision_image_channels': getattr(self.config, 'vision_image_channels', 3),
                'vision_image_height': getattr(self.config, 'vision_image_height', None),
                'vision_image_width': getattr(self.config, 'vision_image_width', None),
                'vision_image_feat_dim': getattr(self.config, 'vision_image_feat_dim', 512),
                'vision_proprio_hidden_dim': getattr(self.config, 'vision_proprio_hidden_dim', 128),
                'vision_fusion_hidden_dim': getattr(self.config, 'vision_fusion_hidden_dim', 512),
                'vision_gru_hidden_dim': getattr(self.config, 'vision_gru_hidden_dim', 512),
                'vision_encoder': getattr(self.config, 'vision_encoder', 'small_cnn'),
                'vision_freeze_encoder': getattr(self.config, 'vision_freeze_encoder', False),
                'vision_frozen_solo_residual': getattr(
                    self.config, 'vision_frozen_solo_residual', False),
                'vision_base_obs_dim': getattr(self.config, 'vision_base_obs_dim', None),
                'vision_solo_checkpoint': getattr(self.config, 'vision_solo_checkpoint', ''),
                'vision_residual_hidden_dim': getattr(self.config, 'vision_residual_hidden_dim', None),
                'vision_residual_num_layers': getattr(self.config, 'vision_residual_num_layers', None),
                'vision_residual_steer_scale': getattr(self.config, 'vision_residual_steer_scale', None),
                'vision_residual_accel_scale': getattr(self.config, 'vision_residual_accel_scale', None),
                'vision_gate_init_bias': getattr(self.config, 'vision_gate_init_bias', None),
                'vision_residual_gate_mode': getattr(
                    self.config, 'vision_residual_gate_mode', 'learned'),
                'vision_residual_moe_experts': getattr(
                    self.config, 'vision_residual_moe_experts', 1),
                'vision_residual_actor_start_steps': getattr(
                    self.config, 'vision_residual_actor_start_steps', None),
                'vision_feature_input_dim': getattr(
                    self.config, 'vision_feature_input_dim', None),
                'vision_use_pretrained_gate': bool(getattr(
                    self.actor, '_use_pretrained_gate', False)),
                'vision_exists_gate_frozen': bool(getattr(
                    self.actor, '_exists_gate_frozen', False)),
                'vision_image_encoder_frozen': bool(
                    hasattr(self.actor, 'image_encoder')
                    and not any(
                        p.requires_grad
                        for p in self.actor.image_encoder.parameters())),
                'hidden_dim': getattr(self.config, 'hidden_dim', None),
                'num_hidden_layers': getattr(self.config, 'num_hidden_layers', None),
                'num_quantiles': getattr(self.config, 'num_quantiles', None),
            },
        }
        if self.alpha_optimizer is not None:
            state['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load(self, path, resume_optimizers=True, load_actor_only=False):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt['actor'])
        snapshot = dict(ckpt.get('config_snapshot', {}) or {})
        if hasattr(self.actor, 'residual_gate_mode'):
            self.actor.residual_gate_mode = str(
                snapshot.get('vision_residual_gate_mode',
                             getattr(self.actor, 'residual_gate_mode', 'learned'))
            )
        if hasattr(self.actor, '_use_pretrained_gate'):
            self.actor._use_pretrained_gate = bool(
                snapshot.get('vision_use_pretrained_gate', False))
            self.actor._exists_gate_frozen = bool(
                snapshot.get('vision_exists_gate_frozen', False))
            if (self.actor._exists_gate_frozen
                    and hasattr(self.actor, 'exists_gate_head')):
                self.actor.exists_gate_head.requires_grad_(False)
        if (snapshot.get('vision_image_encoder_frozen', False)
                and hasattr(self.actor, 'image_encoder')):
            self.actor.image_encoder.requires_grad_(False)
        if not load_actor_only:
            self.critic.load_state_dict(ckpt['critic'])
            self.critic_target.load_state_dict(ckpt['critic_target'])
            self.log_alpha.data.copy_(ckpt['log_alpha'].to(self.device))
            self._update_count = ckpt.get('update_count', 0)
            self._global_step = ckpt.get('global_step', 0)
        if resume_optimizers and not load_actor_only:
            self.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
            if 'actor_bc_optimizer' in ckpt:
                self.actor_bc_optimizer.load_state_dict(ckpt['actor_bc_optimizer'])
            self.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
            if self.alpha_optimizer is not None and 'alpha_optimizer' in ckpt:
                self.alpha_optimizer.load_state_dict(ckpt['alpha_optimizer'])


class FrozenSoloResidualVisionQRSACAgent(VisionQRSACAgent):
    """QR-SAC agent whose actor is a frozen solo policy plus vision residual."""

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        solo_checkpoint,
        device='cuda',
    ):
        num_layers = getattr(config, 'num_hidden_layers', 4)
        weight_init = getattr(config, 'weight_init', 'orthogonal')
        actor = FrozenSoloResidualVisionActor(
            base_obs_dim=actor_proprio_dim,
            action_dim=action_dim,
            solo_hidden_dim=getattr(config, 'hidden_dim', 2048),
            solo_num_layers=num_layers,
            solo_actor_dropout=getattr(config, 'actor_dropout', 0.0),
            image_channels=getattr(config, 'vision_image_channels', 3),
            image_feat_dim=getattr(config, 'vision_image_feat_dim', 512),
            residual_hidden_dim=getattr(config, 'vision_residual_hidden_dim', 512),
            residual_num_layers=getattr(config, 'vision_residual_num_layers', 2),
            steer_residual_scale=getattr(config, 'vision_residual_steer_scale', 0.2),
            accel_residual_scale=getattr(config, 'vision_residual_accel_scale', 0.3),
            gate_init_bias=getattr(config, 'vision_gate_init_bias', -6.0),
            residual_gate_mode=getattr(
                config, 'vision_residual_gate_mode', 'learned'),
            residual_moe_experts=getattr(
                config, 'vision_residual_moe_experts', 1),
            weight_init=weight_init,
            freeze_encoder=getattr(config, 'vision_freeze_encoder', False),
            feature_input_dim=getattr(config, 'vision_feature_input_dim', 0),
        )
        load_info = actor.load_solo_checkpoint(solo_checkpoint, strict=True)
        super().__init__(
            actor_proprio_dim=actor_proprio_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            config=config,
            device=device,
            actor=actor,
        )
        self.solo_load_info = load_info
