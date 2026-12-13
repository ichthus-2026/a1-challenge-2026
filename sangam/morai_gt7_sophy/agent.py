import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gtsophy_sac.assist_wheels import linear_schedule
from gtsophy_sac.model import (
    SocialTwinQuantileCritic,
    TwinQuantileCritic,
    quantile_huber_loss,
)
from morai_gt7_sophy.encoder import random_shift_aug
from morai_gt7_sophy.model import (
    GT7SophyAsymmetricTwinQuantileCritic,
    GT7SophyVisionActor,
    StructuredStateHybridVisionActor,
    TeacherStateHybridVisionActor,
    TeacherStateRecurrentHybridVisionActor,
    STRUCTURED_AUX_TARGET_DIM,
    STRUCTURED_BASE_OBS_DIM,
    STRUCTURED_EGO_DIM,
    STRUCTURED_TRACK_REL_DIM,
)


class GT7SophyVisionAgent:
    """GT7-Sophy-style asymmetric vision QR-SAC agent."""

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        device="cuda",
        n_cameras=1,
        image_height=120,
        image_width=160,
    ):
        self.device = device
        self.config = config
        self.actor_proprio_dim = int(actor_proprio_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.num_quantiles = int(config.num_quantiles)
        self.n_cameras = int(n_cameras)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.use_aug = bool(getattr(config, "use_aug", False))

        num_layers = getattr(config, "num_hidden_layers", 4)
        weight_init = getattr(config, "weight_init", "orthogonal")
        critic_layernorm = getattr(config, "critic_layernorm", False)
        actor_dropout = getattr(config, "actor_dropout", 0.1)

        self.actor = GT7SophyVisionActor(
            proprio_dim=self.actor_proprio_dim,
            action_dim=self.action_dim,
            n_cameras=self.n_cameras,
            img_h=self.image_height,
            img_w=self.image_width,
            image_feat_dim=getattr(config, "image_feat_dim", 512),
            fused_dim=getattr(config, "fused_dim", 512),
            gru_hidden_dim=getattr(config, "gru_hidden_dim", 512),
            hidden_dim=config.hidden_dim,
            num_layers=num_layers,
            weight_init=weight_init,
            dropout=actor_dropout,
        ).to(device)
        self.critic = GT7SophyAsymmetricTwinQuantileCritic(
            critic_obs_dim=self.critic_obs_dim,
            action_dim=self.action_dim,
            hidden_dim=config.hidden_dim,
            num_quantiles=config.num_quantiles,
            num_layers=num_layers,
            weight_init=weight_init,
            use_layernorm=critic_layernorm,
        ).to(device)
        self.critic_target = GT7SophyAsymmetricTwinQuantileCritic(
            critic_obs_dim=self.critic_obs_dim,
            action_dim=self.action_dim,
            hidden_dim=config.hidden_dim,
            num_quantiles=config.num_quantiles,
            num_layers=num_layers,
            weight_init=weight_init,
            use_layernorm=critic_layernorm,
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.requires_grad_(False)

        self.alpha_auto = getattr(config, "alpha_auto", False)
        if self.alpha_auto:
            alpha_init = getattr(config, "alpha_init", None) or 0.1
            self.log_alpha = torch.tensor(
                [math.log(alpha_init)], requires_grad=True, device=device
            )
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(config.alpha_min)
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_lr
            )
        else:
            fixed_val = getattr(config, "alpha_fixed", 0.01)
            self.log_alpha = torch.tensor([math.log(fixed_val)], device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(fixed_val)
            self.alpha_optimizer = None

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )
        self._update_count = 0
        self._global_step = 0

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def set_global_step(self, step):
        self._global_step = int(step)

    def _distill_weight(self):
        start = float(getattr(self.config, "assist_wheels_distill_weight", 0.0))
        if start <= 0.0:
            return 0.0
        end = float(getattr(self.config, "assist_wheels_distill_min_weight", 0.0))
        decay_steps = int(getattr(self.config, "assist_wheels_distill_decay_steps", 0))
        return linear_schedule(self._global_step, start, end, decay_steps)

    def _teacher_distill_loss(self, pred_action, teacher_action):
        if teacher_action is None:
            return pred_action.new_tensor(0.0), 0
        valid = torch.isfinite(teacher_action).all(dim=-1)
        if valid.ndim > 1:
            valid = valid.reshape(-1)
        if not bool(valid.any()):
            return pred_action.new_tensor(0.0), 0
        return F.mse_loss(pred_action[valid], teacher_action[valid]), int(valid.sum().item())

    def _image_batch_to_tensor(self, array):
        tensor = torch.from_numpy(array)
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(self.device, non_blocking=True).float().div_(255.0)
        else:
            tensor = tensor.to(self.device, non_blocking=True).float()
        return tensor

    def _numeric_batch_to_tensor(self, array):
        return torch.from_numpy(array).to(self.device, non_blocking=True).float()

    def _maybe_aug(self, image_t):
        if not self.use_aug:
            return image_t
        return random_shift_aug(image_t)

    @torch.no_grad()
    def select_action_batch(
        self, actor_image_batch, actor_proprio_batch, deterministic=False
    ):
        img_t = self._image_batch_to_tensor(actor_image_batch)
        prop_t = self._numeric_batch_to_tensor(actor_proprio_batch)
        was_training = self.actor.training
        self.actor.eval()
        try:
            actions, _, _, _, _ = self.actor(img_t, prop_t, deterministic=deterministic)
        finally:
            self.actor.train(was_training)
        return actions.cpu().numpy()

    def update(self, batch):
        if "images" in batch:
            return self._update_sequence(batch)
        return self._update_single(batch)

    def _update_single(self, batch):
        actor_image = self._maybe_aug(self._image_batch_to_tensor(batch["actor_image"]))
        actor_proprio = self._numeric_batch_to_tensor(batch["actor_proprio"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        action = self._numeric_batch_to_tensor(batch["action"])
        teacher_action = None
        if batch.get("teacher_action") is not None:
            teacher_action = self._numeric_batch_to_tensor(batch["teacher_action"])
        reward = self._numeric_batch_to_tensor(batch["reward"]).unsqueeze(-1)
        next_actor_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["next_actor_image"])
        )
        next_actor_proprio = self._numeric_batch_to_tensor(batch["next_actor_proprio"])
        next_critic_obs = self._numeric_batch_to_tensor(batch["next_critic_obs"])
        done = self._numeric_batch_to_tensor(batch["done"]).unsqueeze(-1)
        gamma_n = self._numeric_batch_to_tensor(batch["gamma_n"]).unsqueeze(-1)

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_log_prob, _, _, _ = self.actor(
                next_actor_image, next_actor_proprio
            )
            tq1, tq2 = self.critic_target(next_critic_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )

        q1_quantiles, q2_quantiles = self.critic(critic_obs, action)
        critic_loss = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1_quantiles.mean().item(),
            "q2_mean": q2_quantiles.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            new_action, log_prob, mean, _, _ = self.actor(actor_image, actor_proprio)
            q1_new, q2_new = self.critic(critic_obs, new_action)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * log_prob - q_new).mean()
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                torch.tanh(mean),
                teacher_action,
            )
            actor_loss = actor_rl_loss + distill_weight * distill_loss
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.actor_grad_clip
                ).item()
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
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": log_prob.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                }
            )
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = float(distill_count)
            self._soft_update()

        return metrics

    def _update_sequence(self, batch, burn_in=None):
        if burn_in is None:
            burn_in = batch.get("burn_in", 16)

        images = self._maybe_aug(self._image_batch_to_tensor(batch["images"]))
        proprios = self._numeric_batch_to_tensor(batch["proprios"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        actions = self._numeric_batch_to_tensor(batch["actions"])
        teacher_actions = None
        if batch.get("teacher_actions") is not None:
            teacher_actions = self._numeric_batch_to_tensor(batch["teacher_actions"])

        n_rewards = self._numeric_batch_to_tensor(batch["n_step_rewards"])
        n_gamma = self._numeric_batch_to_tensor(batch["n_step_gamma"])
        dones = self._numeric_batch_to_tensor(batch["dones"])
        next_critic = self._numeric_batch_to_tensor(batch["n_step_next_critic"])
        next_proprio = self._numeric_batch_to_tensor(batch["n_step_next_proprio"])
        next_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["n_step_next_image"])
        )

        batch_size, steps = images.shape[:2]
        train_slice = slice(burn_in, steps)
        train_steps = steps - burn_in
        alpha = self.log_alpha.exp().detach()

        train_critic_obs = critic_obs[:, train_slice].reshape(batch_size * train_steps, -1)
        train_actions = actions[:, train_slice].reshape(batch_size * train_steps, -1)
        train_n_rewards = n_rewards[:, train_slice].reshape(batch_size * train_steps, 1)
        train_n_gamma = n_gamma[:, train_slice].reshape(batch_size * train_steps, 1)
        train_dones = dones[:, train_slice].reshape(batch_size * train_steps, 1)
        train_next_critic = next_critic[:, train_slice].reshape(batch_size * train_steps, -1)
        train_next_proprio = next_proprio[:, train_slice].reshape(batch_size * train_steps, -1)
        train_next_image = next_image[:, train_slice].reshape(
            batch_size * train_steps, *images.shape[2:]
        )

        with torch.no_grad():
            _, _, _, _, all_gru_states = self.actor(images, proprios, hidden=None)
            train_hiddens = all_gru_states[:, train_slice]
            train_hiddens = train_hiddens.reshape(batch_size * train_steps, -1)
            train_hiddens = train_hiddens.unsqueeze(0).contiguous()
            next_action, next_log_prob, _, _, _ = self.actor(
                train_next_image,
                train_next_proprio,
                hidden=train_hiddens,
            )
            tq1, tq2 = self.critic_target(train_next_critic, next_action)
            target_q = torch.min(tq1, tq2)
            target_q = train_n_rewards + train_n_gamma * (1 - train_dones) * (
                target_q - alpha * next_log_prob
            )

        q1, q2 = self.critic(train_critic_obs, train_actions)
        critic_loss = quantile_huber_loss(
            q1, target_q, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2, target_q, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1.mean().item(),
            "q2_mean": q2.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            all_actions, all_log_probs, all_means, _, _ = self.actor(images, proprios)
            train_new_actions = all_actions[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_log_probs = all_log_probs[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_teacher_actions = None
            if teacher_actions is not None:
                train_teacher_actions = teacher_actions[:, train_slice].reshape(
                    batch_size * train_steps, -1
                )
            train_mean_actions = torch.tanh(
                all_means[:, train_slice].reshape(batch_size * train_steps, -1)
            )
            q1_new, q2_new = self.critic(train_critic_obs, train_new_actions)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * train_log_probs - q_new).mean()
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                train_mean_actions,
                train_teacher_actions,
            )
            actor_loss = actor_rl_loss + distill_weight * distill_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.actor_grad_clip
                ).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(
                    self.log_alpha.exp()
                    * (train_log_probs.detach() + self.target_entropy)
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": train_log_probs.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                }
            )
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = float(distill_count)
            self._soft_update()

        return metrics

    def _soft_update(self):
        tau = self.config.tau
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.mul_(1.0 - tau).add_(tau * param.data)

    def reinitialize(self):
        for module in self.actor.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GRU):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

        for module in self.critic.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_lr
        )
        if self.alpha_auto and self.alpha_optimizer is not None:
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=self.config.alpha_lr
            )

        self._update_count = 0
        print("[GT7SophyAgent] Network reinitialized", flush=True)

    def _infer_ckpt_actor_proprio_dim(self, ckpt) -> int | None:
        snapshot = dict(ckpt.get("config_snapshot") or {})
        if snapshot.get("actor_proprio_dim", None) is not None:
            return int(snapshot["actor_proprio_dim"])
        actor_state = ckpt.get("actor") or {}
        gru_weight = actor_state.get("gru.weight_ih_l0")
        if gru_weight is None:
            return None
        encoder_dim = int(self.actor.gru.input_size) - int(self.actor_proprio_dim)
        inferred = int(gru_weight.shape[1]) - encoder_dim
        return inferred if inferred >= 0 else None

    def load_actor_state(self, actor_state, *, ckpt_actor_proprio_dim: int | None = None):
        """Load actor weights, expanding the GRU input when proprio dims changed."""
        if ckpt_actor_proprio_dim is None:
            self.actor.load_state_dict(actor_state)
            return {
                "transplanted": False,
                "ckpt_actor_proprio_dim": None,
            }

        try:
            self.actor.load_state_dict(actor_state)
            return {
                "transplanted": False,
                "ckpt_actor_proprio_dim": int(ckpt_actor_proprio_dim),
            }
        except RuntimeError as exc:
            load_error = exc

        current_state = self.actor.state_dict()
        key = "gru.weight_ih_l0"
        if key not in actor_state or key not in current_state:
            raise load_error

        ckpt_actor_proprio_dim = int(ckpt_actor_proprio_dim)
        current_actor_proprio_dim = int(self.actor_proprio_dim)
        current_encoder_dim = int(self.actor.gru.input_size) - current_actor_proprio_dim
        old_weight = actor_state[key]
        old_encoder_dim = int(old_weight.shape[1]) - ckpt_actor_proprio_dim
        if old_encoder_dim != current_encoder_dim:
            raise RuntimeError(
                "cannot transplant GT7 actor GRU input: "
                f"encoder_dim {old_encoder_dim} != {current_encoder_dim}"
            )

        transplanted_state = dict(actor_state)
        new_weight = current_state[key].clone()
        new_weight.zero_()
        new_weight[:, :current_encoder_dim] = old_weight[:, :current_encoder_dim].to(
            device=new_weight.device,
            dtype=new_weight.dtype,
        )
        copy_proprio_dim = min(ckpt_actor_proprio_dim, current_actor_proprio_dim)
        if copy_proprio_dim > 0:
            src_start = current_encoder_dim
            src_end = src_start + copy_proprio_dim
            new_weight[:, src_start:src_end] = old_weight[:, src_start:src_end].to(
                device=new_weight.device,
                dtype=new_weight.dtype,
            )
        transplanted_state[key] = new_weight
        self.actor.load_state_dict(transplanted_state, strict=False)
        return {
            "transplanted": True,
            "ckpt_actor_proprio_dim": ckpt_actor_proprio_dim,
        }

    def save(self, path, extra=None):
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self._update_count,
            "global_step": self._global_step,
            "config_snapshot": {
                "vision_arch": getattr(self.config, "vision_arch", "gt7_sophy"),
                "vision_use_state_numeric": bool(
                    getattr(self.config, "vision_use_state_numeric", False)
                ),
                "actor_proprio_dim": self.actor_proprio_dim,
                "vision_actor_base_numeric_dim": int(
                    getattr(self.config, "vision_actor_base_numeric_dim", self.actor_proprio_dim)
                ),
                "vision_state_numeric_history_steps": int(
                    getattr(self.config, "vision_state_numeric_history_steps", 0)
                ),
                "critic_obs_dim": self.critic_obs_dim,
                "action_dim": self.action_dim,
                "n_cameras": self.n_cameras,
                "image_height": self.image_height,
                "image_width": self.image_width,
            },
        }
        if self.alpha_optimizer is not None:
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load(self, path, resume_optimizers=True):
        ckpt = torch.load(path, map_location=self.device)
        actor_info = self.load_actor_state(
            ckpt["actor"],
            ckpt_actor_proprio_dim=self._infer_ckpt_actor_proprio_dim(ckpt),
        )
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
        self._update_count = ckpt.get("update_count", 0)
        self._global_step = ckpt.get("global_step", 0)
        if actor_info.get("transplanted", False):
            print(
                "[GT7SophyAgent] actor proprio transplant "
                f"{actor_info.get('ckpt_actor_proprio_dim')}->{self.actor_proprio_dim}",
                flush=True,
            )
        if resume_optimizers:
            if not actor_info.get("transplanted", False):
                self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
            self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            if self.alpha_optimizer is not None and "alpha_optimizer" in ckpt:
                self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
            if actor_info.get("transplanted", False):
                print(
                    "[GT7SophyAgent] skipped actor optimizer state due to actor proprio resize",
                    flush=True,
                )


class TeacherStateHybridVisionAgent:
    """State-teacher QR-SAC with a camera residual actor branch."""

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        device="cuda",
        n_cameras=1,
        image_height=120,
        image_width=160,
    ):
        self.device = device
        self.config = config
        self.actor_proprio_dim = int(actor_proprio_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.num_quantiles = int(config.num_quantiles)
        self.n_cameras = int(n_cameras)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.use_aug = bool(getattr(config, "use_aug", False))

        num_layers = getattr(config, "num_hidden_layers", 4)
        weight_init = getattr(config, "weight_init", "orthogonal")
        critic_layernorm = getattr(config, "critic_layernorm", False)
        actor_dropout = getattr(config, "actor_dropout", 0.1)
        social_branch_enabled = bool(getattr(config, "social_branch_enabled", False))
        base_obs_dim = int(getattr(config, "social_base_obs_dim", 573))
        social_obs_dim = int(getattr(config, "social_obs_dim", 36))
        social_hidden_dim = int(getattr(config, "social_hidden_dim", 256))
        social_num_layers = int(getattr(config, "social_num_layers", 2))
        social_total_dim = base_obs_dim + social_obs_dim
        actor_social_branch_enabled = bool(
            social_branch_enabled
            and self.actor_proprio_dim in (base_obs_dim, social_total_dim)
        )
        critic_social_branch_enabled = bool(
            social_branch_enabled and self.critic_obs_dim == social_total_dim
        )
        self.actor_social_branch_enabled = actor_social_branch_enabled
        self.critic_social_branch_enabled = critic_social_branch_enabled

        self.actor = TeacherStateHybridVisionActor(
            obs_dim=self.actor_proprio_dim,
            action_dim=self.action_dim,
            n_cameras=self.n_cameras,
            img_h=self.image_height,
            img_w=self.image_width,
            image_feat_dim=getattr(config, "image_feat_dim", 512),
            hidden_dim=config.hidden_dim,
            num_layers=num_layers,
            weight_init=weight_init,
            dropout=actor_dropout,
            social_branch_enabled=actor_social_branch_enabled,
            base_obs_dim=base_obs_dim,
            social_obs_dim=social_obs_dim,
            social_hidden_dim=social_hidden_dim,
            social_num_layers=social_num_layers,
        ).to(device)
        if critic_social_branch_enabled:
            self.critic = SocialTwinQuantileCritic(
                self.critic_obs_dim,
                self.action_dim,
                config.hidden_dim,
                config.num_quantiles,
                num_layers,
                weight_init,
                use_layernorm=critic_layernorm,
                base_obs_dim=base_obs_dim,
                social_obs_dim=social_obs_dim,
                social_hidden_dim=social_hidden_dim,
                social_num_layers=social_num_layers,
            ).to(device)
            self.critic_target = SocialTwinQuantileCritic(
                self.critic_obs_dim,
                self.action_dim,
                config.hidden_dim,
                config.num_quantiles,
                num_layers,
                weight_init,
                use_layernorm=critic_layernorm,
                base_obs_dim=base_obs_dim,
                social_obs_dim=social_obs_dim,
                social_hidden_dim=social_hidden_dim,
                social_num_layers=social_num_layers,
            ).to(device)
        else:
            self.critic = TwinQuantileCritic(
                self.critic_obs_dim,
                self.action_dim,
                config.hidden_dim,
                config.num_quantiles,
                num_layers,
                weight_init,
                use_layernorm=critic_layernorm,
            ).to(device)
            self.critic_target = TwinQuantileCritic(
                self.critic_obs_dim,
                self.action_dim,
                config.hidden_dim,
                config.num_quantiles,
                num_layers,
                weight_init,
                use_layernorm=critic_layernorm,
            ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.requires_grad_(False)

        self.alpha_auto = getattr(config, "alpha_auto", False)
        if self.alpha_auto:
            alpha_init = getattr(config, "alpha_init", None) or 0.1
            self.log_alpha = torch.tensor(
                [math.log(alpha_init)], requires_grad=True, device=device
            )
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(config.alpha_min)
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_lr
            )
        else:
            fixed_val = getattr(config, "alpha_fixed", 0.01)
            self.log_alpha = torch.tensor([math.log(fixed_val)], device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(fixed_val)
            self.alpha_optimizer = None

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )
        self.assist_wheels_runtime_teacher = bool(
            getattr(config, "assist_wheels_runtime_teacher", True)
        )
        self.hybrid_image_only_steps = int(
            getattr(config, "hybrid_image_only_steps", 0)
        )
        self.hybrid_disable_actor_dropout = bool(
            getattr(config, "hybrid_disable_actor_dropout", False)
        )
        self._actor_update_mode = None
        self._update_count = 0
        self._global_step = 0

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def set_global_step(self, step):
        self._global_step = int(step)
        self._apply_actor_update_mode()

    def _distill_weight(self):
        start = float(getattr(self.config, "assist_wheels_distill_weight", 0.0))
        if start <= 0.0:
            return 0.0
        end = float(getattr(self.config, "assist_wheels_distill_min_weight", 0.0))
        decay_steps = int(getattr(self.config, "assist_wheels_distill_decay_steps", 0))
        return linear_schedule(self._global_step, start, end, decay_steps)

    def _teacher_distill_loss(self, pred_action, teacher_action):
        if teacher_action is None:
            return pred_action.new_tensor(0.0), 0
        valid = torch.isfinite(teacher_action).all(dim=-1)
        if valid.ndim > 1:
            valid = valid.reshape(-1)
        if not bool(valid.any()):
            return pred_action.new_tensor(0.0), 0
        return F.mse_loss(pred_action[valid], teacher_action[valid]), int(valid.sum().item())

    def _image_batch_to_tensor(self, array):
        tensor = torch.from_numpy(array)
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(self.device, non_blocking=True).float().div_(255.0)
        else:
            tensor = tensor.to(self.device, non_blocking=True).float()
        return tensor

    def _numeric_batch_to_tensor(self, array):
        return torch.from_numpy(array).to(self.device, non_blocking=True).float()

    def _maybe_aug(self, image_t):
        if not self.use_aug:
            return image_t
        return random_shift_aug(image_t)

    def _apply_actor_update_mode(self):
        image_only = (
            self.hybrid_image_only_steps > 0
            and self._global_step < self.hybrid_image_only_steps
        )
        mode = "image_only" if image_only else "full"
        if mode == self._actor_update_mode:
            return mode

        for param in self.actor.parameters():
            param.requires_grad_(True)
        if image_only:
            for name, param in self.actor.named_parameters():
                trainable = (
                    name.startswith("image_encoder.")
                    or name.startswith("image_adapter.")
                )
                param.requires_grad_(trainable)
        self._actor_update_mode = mode
        return mode

    def _actor_forward(self, image_t, prop_t, deterministic=False):
        if not self.hybrid_disable_actor_dropout:
            return self.actor(image_t, prop_t, deterministic=deterministic)
        was_training = self.actor.training
        self.actor.eval()
        try:
            return self.actor(image_t, prop_t, deterministic=deterministic)
        finally:
            self.actor.train(was_training)

    @torch.no_grad()
    def select_action_batch(
        self, actor_image_batch, actor_proprio_batch, deterministic=False
    ):
        img_t = self._image_batch_to_tensor(actor_image_batch)
        prop_t = self._numeric_batch_to_tensor(actor_proprio_batch)
        was_training = self.actor.training
        self.actor.eval()
        try:
            actions, _, _ = self.actor(img_t, prop_t, deterministic=deterministic)
        finally:
            self.actor.train(was_training)
        return actions.cpu().numpy()

    def update(self, batch):
        actor_mode = self._apply_actor_update_mode()
        actor_image = self._maybe_aug(self._image_batch_to_tensor(batch["actor_image"]))
        actor_proprio = self._numeric_batch_to_tensor(batch["actor_proprio"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        action = self._numeric_batch_to_tensor(batch["action"])
        teacher_action = None
        if batch.get("teacher_action") is not None:
            teacher_action = self._numeric_batch_to_tensor(batch["teacher_action"])
        reward = self._numeric_batch_to_tensor(batch["reward"]).unsqueeze(-1)
        next_actor_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["next_actor_image"])
        )
        next_actor_proprio = self._numeric_batch_to_tensor(batch["next_actor_proprio"])
        next_critic_obs = self._numeric_batch_to_tensor(batch["next_critic_obs"])
        done = self._numeric_batch_to_tensor(batch["done"]).unsqueeze(-1)
        gamma_n = self._numeric_batch_to_tensor(batch["gamma_n"]).unsqueeze(-1)

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_log_prob, _ = self._actor_forward(
                next_actor_image, next_actor_proprio
            )
            tq1, tq2 = self.critic_target(next_critic_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )

        q1_quantiles, q2_quantiles = self.critic(critic_obs, action)
        critic_loss = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1_quantiles.mean().item(),
            "q2_mean": q2_quantiles.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            new_action, log_prob, mean = self._actor_forward(actor_image, actor_proprio)
            q1_new, q2_new = self.critic(critic_obs, new_action)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * log_prob - q_new).mean()
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                torch.tanh(mean),
                teacher_action,
            )
            actor_loss = actor_rl_loss + distill_weight * distill_loss
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            trainable_actor_params = [
                p for p in self.actor.parameters() if p.requires_grad
            ]
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    trainable_actor_params, self.config.actor_grad_clip
                ).item()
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
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": log_prob.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                    "actor_update_mode": 1.0 if actor_mode == "image_only" else 0.0,
                }
            )
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = distill_count

            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.mul_(1.0 - self.config.tau).add_(self.config.tau * p.data)

        return metrics

    def save(self, path, extra=None):
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self._update_count,
            "global_step": self._global_step,
            "config_snapshot": {
                "vision_arch": "state_hybrid",
                "vision_use_state_numeric": True,
                "actor_proprio_dim": self.actor_proprio_dim,
                "critic_obs_dim": self.critic_obs_dim,
                "action_dim": self.action_dim,
                "n_cameras": self.n_cameras,
                "image_height": self.image_height,
                "image_width": self.image_width,
                "social_branch_enabled": bool(
                    getattr(self.config, "social_branch_enabled", False)
                ),
                "social_base_obs_dim": int(
                    getattr(self.config, "social_base_obs_dim", 573)
                ),
                "social_obs_dim": int(
                    getattr(self.config, "social_obs_dim", 36)
                ),
                "social_hidden_dim": int(
                    getattr(self.config, "social_hidden_dim", 256)
                ),
                "social_num_layers": int(
                    getattr(self.config, "social_num_layers", 2)
                ),
                "actor_social_branch_enabled": self.actor_social_branch_enabled,
                "critic_social_branch_enabled": self.critic_social_branch_enabled,
            },
        }
        if self.alpha_optimizer is not None:
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load(self, path, resume_optimizers=True):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
        self._update_count = ckpt.get("update_count", 0)
        self._global_step = ckpt.get("global_step", 0)
        self._apply_actor_update_mode()
        if resume_optimizers:
            self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
            self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            if self.alpha_optimizer is not None and "alpha_optimizer" in ckpt:
                self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])


class TeacherStateRecurrentHybridVisionAgent(TeacherStateHybridVisionAgent):
    """State-teacher QR-SAC with recurrent camera residuals."""

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        device="cuda",
        n_cameras=1,
        image_height=120,
        image_width=160,
    ):
        super().__init__(
            actor_proprio_dim=actor_proprio_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            config=config,
            device=device,
            n_cameras=n_cameras,
            image_height=image_height,
            image_width=image_width,
        )

        num_layers = getattr(config, "num_hidden_layers", 4)
        weight_init = getattr(config, "weight_init", "orthogonal")
        actor_dropout = getattr(config, "actor_dropout", 0.1)
        base_obs_dim = int(getattr(config, "social_base_obs_dim", 573))
        social_obs_dim = int(getattr(config, "social_obs_dim", 36))
        social_hidden_dim = int(getattr(config, "social_hidden_dim", 256))
        social_num_layers = int(getattr(config, "social_num_layers", 2))

        self.actor = TeacherStateRecurrentHybridVisionActor(
            obs_dim=self.actor_proprio_dim,
            action_dim=self.action_dim,
            n_cameras=self.n_cameras,
            img_h=self.image_height,
            img_w=self.image_width,
            image_feat_dim=getattr(config, "image_feat_dim", 512),
            gru_hidden_dim=getattr(config, "gru_hidden_dim", 512),
            hidden_dim=config.hidden_dim,
            num_layers=num_layers,
            weight_init=weight_init,
            dropout=actor_dropout,
            social_branch_enabled=self.actor_social_branch_enabled,
            base_obs_dim=base_obs_dim,
            social_obs_dim=social_obs_dim,
            social_hidden_dim=social_hidden_dim,
            social_num_layers=social_num_layers,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.vision_seq_len = int(getattr(config, "vision_seq_len", 16))
        self.vision_burn_in = int(getattr(config, "vision_burn_in", 8))
        self._apply_actor_update_mode()

    def _apply_actor_update_mode(self):
        image_only = (
            self.hybrid_image_only_steps > 0
            and self._global_step < self.hybrid_image_only_steps
        )
        mode = "image_only" if image_only else "full"
        if mode == self._actor_update_mode:
            return mode

        for param in self.actor.parameters():
            param.requires_grad_(True)
        if image_only:
            for name, param in self.actor.named_parameters():
                trainable = (
                    name.startswith("image_encoder.")
                    or name.startswith("image_gru.")
                    or name.startswith("image_adapter.")
                )
                param.requires_grad_(trainable)
        self._actor_update_mode = mode
        return mode

    def _actor_forward(self, image_t, prop_t, hidden=None, deterministic=False):
        if not self.hybrid_disable_actor_dropout:
            return self.actor(
                image_t,
                prop_t,
                hidden=hidden,
                deterministic=deterministic,
            )
        dropout_modules = [
            module for module in self.actor.modules() if isinstance(module, nn.Dropout)
        ]
        dropout_states = [module.training for module in dropout_modules]
        for module in dropout_modules:
            module.train(False)
        try:
            return self.actor(
                image_t,
                prop_t,
                hidden=hidden,
                deterministic=deterministic,
            )
        finally:
            for module, was_training in zip(dropout_modules, dropout_states):
                module.train(was_training)

    def _soft_update(self):
        tau = self.config.tau
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.mul_(1.0 - tau).add_(tau * param.data)

    def _recurrent_feature_metrics(self, gru_features):
        with torch.no_grad():
            if gru_features.ndim == 3:
                flat = gru_features.reshape(-1, gru_features.shape[-1])
            else:
                flat = gru_features.reshape(-1, gru_features.shape[-1])
            residual = self.actor.image_adapter(flat)
            return {
                "gru_hidden_norm": flat.norm(dim=-1).mean().item(),
                "image_residual_norm": residual.norm(dim=-1).mean().item(),
            }

    @torch.no_grad()
    def select_action_batch(
        self, actor_image_batch, actor_proprio_batch, deterministic=False
    ):
        img_t = self._image_batch_to_tensor(actor_image_batch)
        prop_t = self._numeric_batch_to_tensor(actor_proprio_batch)
        was_training = self.actor.training
        self.actor.eval()
        try:
            actions, _, _, _, _ = self.actor(
                img_t,
                prop_t,
                deterministic=deterministic,
            )
        finally:
            self.actor.train(was_training)
        return actions.cpu().numpy()

    def update(self, batch):
        actor_mode = self._apply_actor_update_mode()
        if "images" in batch:
            return self._update_sequence(batch, actor_mode=actor_mode)
        return self._update_single(batch, actor_mode=actor_mode)

    def _update_single(self, batch, actor_mode=None):
        if actor_mode is None:
            actor_mode = self._apply_actor_update_mode()

        actor_image = self._maybe_aug(self._image_batch_to_tensor(batch["actor_image"]))
        actor_proprio = self._numeric_batch_to_tensor(batch["actor_proprio"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        action = self._numeric_batch_to_tensor(batch["action"])
        teacher_action = None
        if batch.get("teacher_action") is not None:
            teacher_action = self._numeric_batch_to_tensor(batch["teacher_action"])
        reward = self._numeric_batch_to_tensor(batch["reward"]).unsqueeze(-1)
        next_actor_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["next_actor_image"])
        )
        next_actor_proprio = self._numeric_batch_to_tensor(batch["next_actor_proprio"])
        next_critic_obs = self._numeric_batch_to_tensor(batch["next_critic_obs"])
        done = self._numeric_batch_to_tensor(batch["done"]).unsqueeze(-1)
        gamma_n = self._numeric_batch_to_tensor(batch["gamma_n"]).unsqueeze(-1)

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_log_prob, _, _, _ = self._actor_forward(
                next_actor_image,
                next_actor_proprio,
            )
            tq1, tq2 = self.critic_target(next_critic_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )

        q1_quantiles, q2_quantiles = self.critic(critic_obs, action)
        critic_loss = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1_quantiles.mean().item(),
            "q2_mean": q2_quantiles.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            new_action, log_prob, mean, _, gru_features = self._actor_forward(
                actor_image,
                actor_proprio,
            )
            q1_new, q2_new = self.critic(critic_obs, new_action)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * log_prob - q_new).mean()
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                torch.tanh(mean),
                teacher_action,
            )
            actor_loss = actor_rl_loss + distill_weight * distill_loss
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            trainable_actor_params = [
                p for p in self.actor.parameters() if p.requires_grad
            ]
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    trainable_actor_params, self.config.actor_grad_clip
                ).item()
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
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": log_prob.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                    "actor_update_mode": 1.0 if actor_mode == "image_only" else 0.0,
                }
            )
            metrics.update(self._recurrent_feature_metrics(gru_features))
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = distill_count
            self._soft_update()

        return metrics

    def _update_sequence(self, batch, actor_mode=None):
        if actor_mode is None:
            actor_mode = self._apply_actor_update_mode()
        burn_in = int(batch.get("burn_in", self.vision_burn_in))

        images = self._maybe_aug(self._image_batch_to_tensor(batch["images"]))
        proprios = self._numeric_batch_to_tensor(batch["proprios"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        actions = self._numeric_batch_to_tensor(batch["actions"])
        teacher_actions = None
        if batch.get("teacher_actions") is not None:
            teacher_actions = self._numeric_batch_to_tensor(batch["teacher_actions"])

        n_rewards = self._numeric_batch_to_tensor(batch["n_step_rewards"])
        n_gamma = self._numeric_batch_to_tensor(batch["n_step_gamma"])
        dones = self._numeric_batch_to_tensor(batch["dones"])
        next_critic = self._numeric_batch_to_tensor(batch["n_step_next_critic"])
        next_proprio = self._numeric_batch_to_tensor(batch["n_step_next_proprio"])
        next_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["n_step_next_image"])
        )

        batch_size, steps = images.shape[:2]
        if burn_in >= steps:
            raise ValueError(
                f"burn_in={burn_in} must be smaller than sequence steps={steps}"
            )
        train_slice = slice(burn_in, steps)
        train_steps = steps - burn_in
        alpha = self.log_alpha.exp().detach()

        train_critic_obs = critic_obs[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_actions = actions[:, train_slice].reshape(batch_size * train_steps, -1)
        train_n_rewards = n_rewards[:, train_slice].reshape(batch_size * train_steps, 1)
        train_n_gamma = n_gamma[:, train_slice].reshape(batch_size * train_steps, 1)
        train_dones = dones[:, train_slice].reshape(batch_size * train_steps, 1)
        train_next_critic = next_critic[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_next_proprio = next_proprio[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_next_image = next_image[:, train_slice].reshape(
            batch_size * train_steps, *images.shape[2:]
        )

        with torch.no_grad():
            _, _, _, _, all_gru_states = self._actor_forward(images, proprios)
            train_hiddens = all_gru_states[:, train_slice]
            train_hiddens = train_hiddens.reshape(batch_size * train_steps, -1)
            train_hiddens = train_hiddens.unsqueeze(0).contiguous()
            next_action, next_log_prob, _, _, _ = self._actor_forward(
                train_next_image,
                train_next_proprio,
                hidden=train_hiddens,
            )
            tq1, tq2 = self.critic_target(train_next_critic, next_action)
            target_q = torch.min(tq1, tq2)
            target_q = train_n_rewards + train_n_gamma * (1 - train_dones) * (
                target_q - alpha * next_log_prob
            )

        q1, q2 = self.critic(train_critic_obs, train_actions)
        critic_loss = quantile_huber_loss(
            q1, target_q, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2, target_q, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1.mean().item(),
            "q2_mean": q2.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            all_actions, all_log_probs, all_means, _, all_gru_states = self._actor_forward(
                images,
                proprios,
            )
            train_new_actions = all_actions[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_log_probs = all_log_probs[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_mean_actions = torch.tanh(
                all_means[:, train_slice].reshape(batch_size * train_steps, -1)
            )
            train_teacher_actions = None
            if teacher_actions is not None:
                train_teacher_actions = teacher_actions[:, train_slice].reshape(
                    batch_size * train_steps, -1
                )

            q1_new, q2_new = self.critic(train_critic_obs, train_new_actions)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * train_log_probs - q_new).mean()
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                train_mean_actions,
                train_teacher_actions,
            )
            actor_loss = actor_rl_loss + distill_weight * distill_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            trainable_actor_params = [
                p for p in self.actor.parameters() if p.requires_grad
            ]
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    trainable_actor_params, self.config.actor_grad_clip
                ).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(
                    self.log_alpha.exp()
                    * (train_log_probs.detach() + self.target_entropy)
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": train_log_probs.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                    "actor_update_mode": 1.0 if actor_mode == "image_only" else 0.0,
                }
            )
            metrics.update(
                self._recurrent_feature_metrics(all_gru_states[:, train_slice])
            )
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = float(distill_count)
            self._soft_update()

        return metrics

    def save(self, path, extra=None):
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self._update_count,
            "global_step": self._global_step,
            "config_snapshot": {
                "vision_arch": "state_recurrent_hybrid",
                "vision_use_state_numeric": True,
                "actor_proprio_dim": self.actor_proprio_dim,
                "critic_obs_dim": self.critic_obs_dim,
                "action_dim": self.action_dim,
                "n_cameras": self.n_cameras,
                "image_height": self.image_height,
                "image_width": self.image_width,
                "image_feat_dim": int(getattr(self.config, "image_feat_dim", 512)),
                "gru_hidden_dim": int(getattr(self.config, "gru_hidden_dim", 512)),
                "vision_seq_len": int(getattr(self.config, "vision_seq_len", 16)),
                "vision_burn_in": int(getattr(self.config, "vision_burn_in", 8)),
                "social_branch_enabled": bool(
                    getattr(self.config, "social_branch_enabled", False)
                ),
                "social_base_obs_dim": int(
                    getattr(self.config, "social_base_obs_dim", 573)
                ),
                "social_obs_dim": int(getattr(self.config, "social_obs_dim", 36)),
                "social_hidden_dim": int(
                    getattr(self.config, "social_hidden_dim", 256)
                ),
                "social_num_layers": int(
                    getattr(self.config, "social_num_layers", 2)
                ),
                "actor_social_branch_enabled": self.actor_social_branch_enabled,
                "critic_social_branch_enabled": self.critic_social_branch_enabled,
            },
        }
        if self.alpha_optimizer is not None:
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)


class StructuredStateHybridVisionAgent(TeacherStateRecurrentHybridVisionAgent):
    """Structured state+vision hybrid tuned for from-scratch training.

    Actor design:
    - image encoder + temporal GRU
    - explicit local scalar trunk
    - explicit 60-point map GRU
    - gated fusion across local/map/image features

    To stop the vision branch from behaving like pure noise, the actor also
    predicts a small set of camera-visible local targets.
    """

    def __init__(
        self,
        actor_proprio_dim,
        critic_obs_dim,
        action_dim,
        config,
        device="cuda",
        n_cameras=1,
        image_height=120,
        image_width=160,
    ):
        super().__init__(
            actor_proprio_dim=actor_proprio_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            config=config,
            device=device,
            n_cameras=n_cameras,
            image_height=image_height,
            image_width=image_width,
        )

        num_layers = getattr(config, "num_hidden_layers", 4)
        weight_init = getattr(config, "weight_init", "orthogonal")
        actor_dropout = getattr(config, "actor_dropout", 0.0)

        self.actor = StructuredStateHybridVisionActor(
            obs_dim=self.actor_proprio_dim,
            action_dim=self.action_dim,
            n_cameras=self.n_cameras,
            img_h=self.image_height,
            img_w=self.image_width,
            image_feat_dim=getattr(config, "image_feat_dim", 512),
            gru_hidden_dim=getattr(config, "gru_hidden_dim", 256),
            branch_hidden_dim=getattr(config, "hybrid_branch_hidden_dim", 256),
            hidden_dim=config.hidden_dim,
            num_layers=num_layers,
            weight_init=weight_init,
            dropout=actor_dropout,
        ).to(device)
        self.actor_social_branch_enabled = False
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.vision_seq_len = int(getattr(config, "vision_seq_len", 16))
        self.vision_burn_in = int(getattr(config, "vision_burn_in", 8))
        self.hybrid_aux_weight = float(getattr(config, "hybrid_aux_weight", 0.0))
        self._apply_actor_update_mode()

    def _apply_actor_update_mode(self):
        image_only = (
            self.hybrid_image_only_steps > 0
            and self._global_step < self.hybrid_image_only_steps
        )
        mode = "image_only" if image_only else "full"
        if mode == self._actor_update_mode:
            return mode

        for param in self.actor.parameters():
            param.requires_grad_(True)
        if image_only:
            for name, param in self.actor.named_parameters():
                trainable = (
                    name.startswith("image_encoder.")
                    or name.startswith("image_gru.")
                    or name.startswith("image_gate.")
                    or name.startswith("image_aux_head.")
                )
                param.requires_grad_(trainable)
        self._actor_update_mode = mode
        return mode

    def _actor_forward(self, image_t, prop_t, hidden=None, deterministic=False):
        if not self.hybrid_disable_actor_dropout:
            return self.actor(
                image_t,
                prop_t,
                hidden=hidden,
                deterministic=deterministic,
            )
        dropout_modules = [
            module for module in self.actor.modules() if isinstance(module, nn.Dropout)
        ]
        dropout_states = [module.training for module in dropout_modules]
        for module in dropout_modules:
            module.train(False)
        try:
            return self.actor(
                image_t,
                prop_t,
                hidden=hidden,
                deterministic=deterministic,
            )
        finally:
            for module, was_training in zip(dropout_modules, dropout_states):
                module.train(was_training)

    def _structured_aux_targets(self, proprio_t):
        if proprio_t.shape[-1] < STRUCTURED_BASE_OBS_DIM:
            raise ValueError(
                "StructuredStateHybridVisionAgent requires actor proprio dim "
                f">= {STRUCTURED_BASE_OBS_DIM}, got {proprio_t.shape[-1]}"
            )

        targets = torch.cat(
            [
                proprio_t[..., 0:2],  # forward/lateral speed
                proprio_t[..., 4:5],  # yaw rate
                proprio_t[
                    ...,
                    STRUCTURED_EGO_DIM : STRUCTURED_EGO_DIM + 5,
                ],  # local track-relative state only
                proprio_t[
                    ...,
                    STRUCTURED_BASE_OBS_DIM - 2 : STRUCTURED_BASE_OBS_DIM,
                ],  # off-course / wall-contact flags
            ],
            dim=-1,
        )
        if targets.shape[-1] != STRUCTURED_AUX_TARGET_DIM:
            raise RuntimeError(
                "structured aux target dim mismatch: "
                f"{targets.shape[-1]} != {STRUCTURED_AUX_TARGET_DIM}"
            )
        return targets

    def _structured_feature_metrics(self, image_seq, aux_pred=None):
        metrics = {}
        with torch.no_grad():
            flat = image_seq.reshape(-1, image_seq.shape[-1])
            metrics["image_hidden_norm"] = flat.norm(dim=-1).mean().item()
            if aux_pred is not None:
                aux_flat = aux_pred.reshape(-1, aux_pred.shape[-1])
                metrics["aux_pred_abs_mean"] = aux_flat.abs().mean().item()
        return metrics

    @torch.no_grad()
    def select_action_batch(
        self, actor_image_batch, actor_proprio_batch, deterministic=False
    ):
        img_t = self._image_batch_to_tensor(actor_image_batch)
        prop_t = self._numeric_batch_to_tensor(actor_proprio_batch)
        was_training = self.actor.training
        self.actor.eval()
        try:
            actions, _, _, _, _, _ = self.actor(
                img_t,
                prop_t,
                deterministic=deterministic,
            )
        finally:
            self.actor.train(was_training)
        return actions.cpu().numpy()

    def _update_single(self, batch, actor_mode=None):
        if actor_mode is None:
            actor_mode = self._apply_actor_update_mode()

        actor_image = self._maybe_aug(self._image_batch_to_tensor(batch["actor_image"]))
        actor_proprio = self._numeric_batch_to_tensor(batch["actor_proprio"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        action = self._numeric_batch_to_tensor(batch["action"])
        teacher_action = None
        if batch.get("teacher_action") is not None:
            teacher_action = self._numeric_batch_to_tensor(batch["teacher_action"])
        reward = self._numeric_batch_to_tensor(batch["reward"]).unsqueeze(-1)
        next_actor_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["next_actor_image"])
        )
        next_actor_proprio = self._numeric_batch_to_tensor(batch["next_actor_proprio"])
        next_critic_obs = self._numeric_batch_to_tensor(batch["next_critic_obs"])
        done = self._numeric_batch_to_tensor(batch["done"]).unsqueeze(-1)
        gamma_n = self._numeric_batch_to_tensor(batch["gamma_n"]).unsqueeze(-1)

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_log_prob, _, _, _, _ = self._actor_forward(
                next_actor_image,
                next_actor_proprio,
            )
            tq1, tq2 = self.critic_target(next_critic_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )

        q1_quantiles, q2_quantiles = self.critic(critic_obs, action)
        critic_loss = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1_quantiles.mean().item(),
            "q2_mean": q2_quantiles.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            (
                new_action,
                log_prob,
                mean,
                _,
                image_seq,
                aux_pred,
            ) = self._actor_forward(actor_image, actor_proprio)
            q1_new, q2_new = self.critic(critic_obs, new_action)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * log_prob - q_new).mean()
            aux_targets = self._structured_aux_targets(actor_proprio)
            aux_loss = F.smooth_l1_loss(aux_pred, aux_targets)
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                torch.tanh(mean),
                teacher_action,
            )
            actor_loss = (
                actor_rl_loss
                + self.hybrid_aux_weight * aux_loss
                + distill_weight * distill_loss
            )

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            trainable_actor_params = [
                p for p in self.actor.parameters() if p.requires_grad
            ]
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    trainable_actor_params, self.config.actor_grad_clip
                ).item()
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
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "actor_aux_loss": aux_loss.item(),
                    "actor_aux_weight": self.hybrid_aux_weight,
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": log_prob.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                    "actor_update_mode": 1.0 if actor_mode == "image_only" else 0.0,
                }
            )
            metrics.update(self._structured_feature_metrics(image_seq, aux_pred))
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = float(distill_count)
            self._soft_update()

        return metrics

    def _update_sequence(self, batch, actor_mode=None):
        if actor_mode is None:
            actor_mode = self._apply_actor_update_mode()
        burn_in = int(batch.get("burn_in", self.vision_burn_in))

        images = self._maybe_aug(self._image_batch_to_tensor(batch["images"]))
        proprios = self._numeric_batch_to_tensor(batch["proprios"])
        critic_obs = self._numeric_batch_to_tensor(batch["critic_obs"])
        actions = self._numeric_batch_to_tensor(batch["actions"])
        teacher_actions = None
        if batch.get("teacher_actions") is not None:
            teacher_actions = self._numeric_batch_to_tensor(batch["teacher_actions"])

        n_rewards = self._numeric_batch_to_tensor(batch["n_step_rewards"])
        n_gamma = self._numeric_batch_to_tensor(batch["n_step_gamma"])
        dones = self._numeric_batch_to_tensor(batch["dones"])
        next_critic = self._numeric_batch_to_tensor(batch["n_step_next_critic"])
        next_proprio = self._numeric_batch_to_tensor(batch["n_step_next_proprio"])
        next_image = self._maybe_aug(
            self._image_batch_to_tensor(batch["n_step_next_image"])
        )

        batch_size, steps = images.shape[:2]
        if burn_in >= steps:
            raise ValueError(
                f"burn_in={burn_in} must be smaller than sequence steps={steps}"
            )
        train_slice = slice(burn_in, steps)
        train_steps = steps - burn_in
        alpha = self.log_alpha.exp().detach()

        train_critic_obs = critic_obs[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_actions = actions[:, train_slice].reshape(batch_size * train_steps, -1)
        train_n_rewards = n_rewards[:, train_slice].reshape(batch_size * train_steps, 1)
        train_n_gamma = n_gamma[:, train_slice].reshape(batch_size * train_steps, 1)
        train_dones = dones[:, train_slice].reshape(batch_size * train_steps, 1)
        train_next_critic = next_critic[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_next_proprio = next_proprio[:, train_slice].reshape(
            batch_size * train_steps, -1
        )
        train_next_image = next_image[:, train_slice].reshape(
            batch_size * train_steps, *images.shape[2:]
        )

        with torch.no_grad():
            _, _, _, _, all_image_seq, _ = self._actor_forward(images, proprios)
            train_hiddens = all_image_seq[:, train_slice]
            train_hiddens = train_hiddens.reshape(batch_size * train_steps, -1)
            train_hiddens = train_hiddens.unsqueeze(0).contiguous()
            next_action, next_log_prob, _, _, _, _ = self._actor_forward(
                train_next_image,
                train_next_proprio,
                hidden=train_hiddens,
            )
            tq1, tq2 = self.critic_target(train_next_critic, next_action)
            target_q = torch.min(tq1, tq2)
            target_q = train_n_rewards + train_n_gamma * (1 - train_dones) * (
                target_q - alpha * next_log_prob
            )

        q1, q2 = self.critic(train_critic_obs, train_actions)
        critic_loss = quantile_huber_loss(
            q1, target_q, self.critic.taus, self.config.kappa
        ) + quantile_huber_loss(
            q2, target_q, self.critic.taus, self.config.kappa
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.config.critic_grad_clip > 0:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.critic_grad_clip
            ).item()
        self.critic_optimizer.step()

        self._update_count += 1
        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1.mean().item(),
            "q2_mean": q2.mean().item(),
            "critic_grad_norm": critic_grad_norm,
        }

        if self._update_count % self.config.policy_freq == 0:
            (
                all_actions,
                all_log_probs,
                all_means,
                _,
                all_image_seq,
                all_aux_pred,
            ) = self._actor_forward(images, proprios)
            train_new_actions = all_actions[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_log_probs = all_log_probs[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_mean_actions = torch.tanh(
                all_means[:, train_slice].reshape(batch_size * train_steps, -1)
            )
            train_aux_pred = all_aux_pred[:, train_slice].reshape(
                batch_size * train_steps, -1
            )
            train_aux_targets = self._structured_aux_targets(
                proprios[:, train_slice]
            ).reshape(batch_size * train_steps, -1)
            train_teacher_actions = None
            if teacher_actions is not None:
                train_teacher_actions = teacher_actions[:, train_slice].reshape(
                    batch_size * train_steps, -1
                )

            q1_new, q2_new = self.critic(train_critic_obs, train_new_actions)
            q_new = torch.min(
                q1_new.mean(dim=-1, keepdim=True),
                q2_new.mean(dim=-1, keepdim=True),
            )
            actor_rl_loss = (alpha * train_log_probs - q_new).mean()
            aux_loss = F.smooth_l1_loss(train_aux_pred, train_aux_targets)
            distill_weight = self._distill_weight()
            distill_loss, distill_count = self._teacher_distill_loss(
                train_mean_actions,
                train_teacher_actions,
            )
            actor_loss = (
                actor_rl_loss
                + self.hybrid_aux_weight * aux_loss
                + distill_weight * distill_loss
            )

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            trainable_actor_params = [
                p for p in self.actor.parameters() if p.requires_grad
            ]
            if getattr(self.config, "actor_grad_clip", 0) > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    trainable_actor_params, self.config.actor_grad_clip
                ).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(
                    self.log_alpha.exp()
                    * (train_log_probs.detach() + self.target_entropy)
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics["alpha_loss"] = alpha_loss.item()

            metrics.update(
                {
                    "actor_loss": actor_loss.item(),
                    "actor_rl_loss": actor_rl_loss.item(),
                    "actor_aux_loss": aux_loss.item(),
                    "actor_aux_weight": self.hybrid_aux_weight,
                    "alpha": self.log_alpha.exp().item(),
                    "log_prob": train_log_probs.mean().item(),
                    "actor_grad_norm": actor_grad_norm,
                    "actor_update_mode": 1.0 if actor_mode == "image_only" else 0.0,
                }
            )
            metrics.update(
                self._structured_feature_metrics(
                    all_image_seq[:, train_slice],
                    all_aux_pred[:, train_slice],
                )
            )
            if distill_count > 0 or distill_weight > 0.0:
                metrics["distill_loss"] = distill_loss.item()
                metrics["distill_weight"] = distill_weight
                metrics["distill_samples"] = float(distill_count)
            self._soft_update()

        return metrics

    def save(self, path, extra=None):
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self._update_count,
            "global_step": self._global_step,
            "config_snapshot": {
                "vision_arch": "state_structured_hybrid",
                "vision_use_state_numeric": True,
                "actor_proprio_dim": self.actor_proprio_dim,
                "critic_obs_dim": self.critic_obs_dim,
                "action_dim": self.action_dim,
                "n_cameras": self.n_cameras,
                "image_height": self.image_height,
                "image_width": self.image_width,
                "image_feat_dim": int(getattr(self.config, "image_feat_dim", 512)),
                "gru_hidden_dim": int(getattr(self.config, "gru_hidden_dim", 256)),
                "hybrid_branch_hidden_dim": int(
                    getattr(self.config, "hybrid_branch_hidden_dim", 256)
                ),
                "hybrid_aux_weight": float(
                    getattr(self.config, "hybrid_aux_weight", 0.0)
                ),
                "vision_seq_len": int(getattr(self.config, "vision_seq_len", 16)),
                "vision_burn_in": int(getattr(self.config, "vision_burn_in", 8)),
                "actor_social_branch_enabled": False,
                "critic_social_branch_enabled": self.critic_social_branch_enabled,
            },
        }
        if self.alpha_optimizer is not None:
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)
