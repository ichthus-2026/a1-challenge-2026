import os

import numpy as np
import torch

from gtsophy_sac.config import GTSophyConfig
from gtsophy_sac.model import QRSACAgent


def _infer_obs_dim(actor_state):
    if "trunk.0.weight" in actor_state:
        return int(actor_state["trunk.0.weight"].shape[1])
    if "base_trunk.0.weight" in actor_state and "social_trunk.0.weight" in actor_state:
        return int(
            actor_state["base_trunk.0.weight"].shape[1]
            + actor_state["social_trunk.0.weight"].shape[1]
        )
    raise ValueError("could not infer teacher obs_dim from actor state dict")


def _extract_config_snapshot(ckpt):
    snapshot = dict(ckpt.get("config_snapshot") or {})
    actor_state = ckpt.get("actor") or {}
    if "obs_dim" not in snapshot:
        snapshot["obs_dim"] = _infer_obs_dim(actor_state)
    if "action_dim" not in snapshot:
        if "mean_head.weight" not in actor_state:
            raise ValueError("could not infer teacher action_dim from actor state dict")
        snapshot["action_dim"] = int(actor_state["mean_head.weight"].shape[0])
    if "hidden_dim" not in snapshot and "mean_head.weight" in actor_state:
        snapshot["hidden_dim"] = int(actor_state["mean_head.weight"].shape[1])
    return snapshot


class AssistWheelsTeacher:
    """Frozen state-policy teacher used to initialize a vision student."""

    def __init__(self, checkpoint_path, agent, config_snapshot):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.agent = agent
        self.config_snapshot = dict(config_snapshot)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device="cuda"):
        ckpt = torch.load(checkpoint_path, map_location=device)
        snapshot = _extract_config_snapshot(ckpt)
        cfg_kwargs = {
            key: value
            for key, value in snapshot.items()
            if hasattr(GTSophyConfig, key)
        }
        config = GTSophyConfig(**cfg_kwargs)
        agent = QRSACAgent(
            int(snapshot["obs_dim"]),
            int(snapshot["action_dim"]),
            config,
            device=device,
        )
        agent.load(checkpoint_path, resume_optimizers=False)
        agent.actor.eval()
        agent.critic.eval()
        agent.critic_target.eval()
        return cls(checkpoint_path, agent, snapshot)

    @property
    def obs_dim(self):
        return int(self.config_snapshot["obs_dim"])

    @property
    def action_dim(self):
        return int(self.config_snapshot["action_dim"])

    @torch.no_grad()
    def select_action_batch(self, obs_batch, deterministic=True):
        obs = np.asarray(obs_batch, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(
                f"teacher expected obs batch shape (B,{self.obs_dim}), got {obs.shape}"
            )
        return self.agent.select_action_batch(
            obs,
            deterministic=deterministic,
        ).astype(np.float32, copy=False)

    def copy_action_heads_into(self, student_actor):
        """Copy compatible action heads into a vision actor when shapes align."""
        teacher_state = self.agent.actor.state_dict()
        student_state = student_actor.state_dict()
        copied = []
        for key in (
            "mean_head.weight",
            "mean_head.bias",
            "log_std_head.weight",
            "log_std_head.bias",
        ):
            if key not in teacher_state or key not in student_state:
                continue
            if teacher_state[key].shape != student_state[key].shape:
                continue
            student_state[key] = teacher_state[key].to(
                device=student_state[key].device,
                dtype=student_state[key].dtype,
            )
            copied.append(key)
        if copied:
            student_actor.load_state_dict(student_state, strict=False)
        return copied

    def copy_compatible_actor_weights_into(self, student_actor, exclude_prefixes=()):
        """Copy every compatible actor tensor, excluding requested prefixes."""
        teacher_state = self.agent.actor.state_dict()
        student_state = student_actor.state_dict()
        copied = []
        for key, value in teacher_state.items():
            if any(key.startswith(prefix) for prefix in exclude_prefixes):
                continue
            if key not in student_state:
                continue
            if value.shape != student_state[key].shape:
                continue
            student_state[key] = value.to(
                device=student_state[key].device,
                dtype=student_state[key].dtype,
            )
            copied.append(key)
        if copied:
            student_actor.load_state_dict(student_state, strict=False)
        return copied


def linear_schedule(step, start_value, end_value, decay_steps):
    if decay_steps <= 0:
        return float(start_value)
    mix = min(max(float(step) / float(decay_steps), 0.0), 1.0)
    return float(start_value) + (float(end_value) - float(start_value)) * mix
