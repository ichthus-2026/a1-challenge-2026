"""Vision asymmetric QR-SAC model components.

Canonical Phase 2 direction:
- Actor sees deployable inputs only: Cam1 RGB + ego-safe proprio.
- Critic sees privileged numeric state obs + action, matching the stable
  state-based QR-SAC critic path.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from gtsophy_sac.model import (
    Actor,
    DeepSetsActor,
    LOG_STD_MAX,
    LOG_STD_MIN,
    QuantileCritic,
    _build_mlp,
    _init_weights,
)


class SmallCNNEncoder(nn.Module):
    """Compact RGB encoder for 120x160 or 224x224 style inputs."""

    def __init__(self, in_channels: int = 3, out_dim: int = 512):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, self.out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(image))


class VisionFeatureAdapter(nn.Module):
    """Adapter for pre-extracted vision features (e.g. DINOv3 CLS+patch_avg).

    Replaces ``SmallCNNEncoder`` when the upstream pipeline already supplies a
    flat ``(B, F)`` feature vector. Cheap LayerNorm + 2-layer MLP keeps the
    receiving residual trunk from being driven by raw frozen features.
    """

    def __init__(self, in_dim: int, out_dim: int = 512,
                 hidden_dim: int | None = None):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        hidden = int(hidden_dim) if hidden_dim is not None else self.out_dim
        self.norm = nn.LayerNorm(self.in_dim)
        self.fc = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(feature))


class EgoProprioEncoder(nn.Module):
    """Small projection for deployment-safe ego proprio features."""

    def __init__(self, proprio_dim: int, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.proprio_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        return self.net(proprio)


class VisionActor(nn.Module):
    """Camera + ego-proprio recurrent actor with SAC Gaussian head.

    Inputs:
        image: (B,C,H,W) or (B,T,C,H,W), float in [0,1]
        proprio: (B,P) or (B,T,P)

    Returns:
        action: tanh-squashed action in [-1, 1]
        log_prob: tanh-corrected Gaussian log-prob
        mean: unsquashed Gaussian mean
        hidden_out: GRU hidden state
        gru_states: per-step GRU output, shaped (B,T,H)
    """

    def __init__(
        self,
        proprio_dim: int,
        action_dim: int,
        image_channels: int = 3,
        image_feat_dim: int = 512,
        proprio_hidden_dim: int = 128,
        proprio_feat_dim: int = 128,
        fusion_hidden_dim: int = 512,
        gru_hidden_dim: int = 512,
        hidden_dim: int = 2048,
        num_layers: int = 4,
        weight_init: str = 'orthogonal',
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.image_channels = int(image_channels)
        self.image_feat_dim = int(image_feat_dim)
        self.proprio_feat_dim = int(proprio_feat_dim)
        self.fusion_hidden_dim = int(fusion_hidden_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.freeze_encoder = bool(freeze_encoder)

        self.image_encoder = SmallCNNEncoder(
            in_channels=self.image_channels,
            out_dim=self.image_feat_dim,
        )
        self.proprio_encoder = EgoProprioEncoder(
            proprio_dim=self.proprio_dim,
            hidden_dim=int(proprio_hidden_dim),
            out_dim=self.proprio_feat_dim,
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.image_feat_dim + self.proprio_feat_dim, self.fusion_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=self.fusion_hidden_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.trunk = _build_mlp(
            self.gru_hidden_dim,
            hidden_dim,
            num_layers,
            dropout=0.0,
        )
        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

        self._init(weight_init)
        if self.freeze_encoder:
            for param in self.image_encoder.parameters():
                param.requires_grad_(False)

    def _init(self, weight_init: str) -> None:
        _init_weights(self.image_encoder, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.proprio_encoder, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.fusion, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def _flatten_sequence(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
        squeeze_time = False
        if image.ndim == 4:
            image = image.unsqueeze(1)
            proprio = proprio.unsqueeze(1)
            squeeze_time = True

        if image.ndim != 5:
            raise ValueError(
                f'expected image shape (B,T,C,H,W) or (B,C,H,W), got {tuple(image.shape)}'
            )
        if proprio.ndim != 3:
            raise ValueError(
                f'expected proprio shape (B,T,P) or (B,P), got {tuple(proprio.shape)}'
            )
        if image.shape[0] != proprio.shape[0] or image.shape[1] != proprio.shape[1]:
            raise ValueError(
                f'image/proprio batch-time mismatch: {tuple(image.shape)} vs {tuple(proprio.shape)}'
            )
        if image.shape[2] != self.image_channels:
            raise ValueError(
                f'image channel mismatch: expected {self.image_channels}, got {image.shape[2]}'
            )
        if proprio.shape[-1] != self.proprio_dim:
            raise ValueError(
                f'proprio dim mismatch: expected {self.proprio_dim}, got {proprio.shape[-1]}'
            )

        bsz, steps = image.shape[:2]
        return image, proprio, bsz, steps, squeeze_time

    def forward(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        image, proprio, bsz, steps, squeeze_time = self._flatten_sequence(image, proprio)

        flat_image = image.reshape(bsz * steps, *image.shape[2:])
        flat_prop = proprio.reshape(bsz * steps, -1)
        image_feat = self.image_encoder(flat_image)
        prop_feat = self.proprio_encoder(flat_prop)
        fused = self.fusion(torch.cat([image_feat, prop_feat], dim=-1))
        gru_in = fused.reshape(bsz, steps, -1)

        gru_out, hidden_out = self.gru(gru_in, hidden)
        features = self.trunk(gru_out.reshape(bsz * steps, -1))
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = action.reshape(bsz, steps, -1)
        log_prob = log_prob.reshape(bsz, steps, -1)
        mean = mean.reshape(bsz, steps, -1)
        gru_states = gru_out.reshape(bsz, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]
        return action, log_prob, mean, hidden_out, gru_states

    @torch.no_grad()
    def deterministic_action(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        action, _, _, _, _ = self.forward(image, proprio, deterministic=True)
        return action


class FeatureRecurrentVisionActor(nn.Module):
    """Pre-extracted visual feature + deploy-safe ego/map recurrent actor.

    This is the direct actor path for DINOv3/region-token features. It does not
    add an action-space residual on top of a privileged state actor.
    """

    def __init__(
        self,
        feature_input_dim: int,
        proprio_dim: int,
        action_dim: int,
        image_feat_dim: int = 512,
        proprio_hidden_dim: int = 128,
        proprio_feat_dim: int = 128,
        fusion_hidden_dim: int = 512,
        gru_hidden_dim: int = 512,
        hidden_dim: int = 2048,
        num_layers: int = 4,
        weight_init: str = 'orthogonal',
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.feature_input_dim = int(feature_input_dim)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.image_feat_dim = int(image_feat_dim)
        self.proprio_feat_dim = int(proprio_feat_dim)
        self.fusion_hidden_dim = int(fusion_hidden_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.freeze_encoder = bool(freeze_encoder)

        self.image_encoder = VisionFeatureAdapter(
            in_dim=self.feature_input_dim,
            out_dim=self.image_feat_dim,
        )
        self.proprio_encoder = EgoProprioEncoder(
            proprio_dim=self.proprio_dim,
            hidden_dim=int(proprio_hidden_dim),
            out_dim=self.proprio_feat_dim,
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.image_feat_dim + self.proprio_feat_dim, self.fusion_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=self.fusion_hidden_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.trunk = _build_mlp(
            self.gru_hidden_dim,
            hidden_dim,
            num_layers,
            dropout=0.0,
        )
        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

        self._init(weight_init)
        if self.freeze_encoder:
            for param in self.image_encoder.parameters():
                param.requires_grad_(False)

    def _init(self, weight_init: str) -> None:
        _init_weights(self.image_encoder, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.proprio_encoder, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.fusion, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def _flatten_sequence(
        self,
        feature: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
        squeeze_time = False
        if feature.ndim == 2:
            feature = feature.unsqueeze(1)
            proprio = proprio.unsqueeze(1)
            squeeze_time = True

        if feature.ndim != 3:
            raise ValueError(
                f'expected feature shape (B,T,F) or (B,F), got {tuple(feature.shape)}'
            )
        if proprio.ndim != 3:
            raise ValueError(
                f'expected proprio shape (B,T,P) or (B,P), got {tuple(proprio.shape)}'
            )
        if feature.shape[0] != proprio.shape[0] or feature.shape[1] != proprio.shape[1]:
            raise ValueError(
                f'feature/proprio batch-time mismatch: {tuple(feature.shape)} vs {tuple(proprio.shape)}'
            )
        if feature.shape[-1] != self.feature_input_dim:
            raise ValueError(
                f'feature dim mismatch: expected {self.feature_input_dim}, got {feature.shape[-1]}'
            )
        if proprio.shape[-1] != self.proprio_dim:
            raise ValueError(
                f'proprio dim mismatch: expected {self.proprio_dim}, got {proprio.shape[-1]}'
            )

        bsz, steps = feature.shape[:2]
        return feature, proprio, bsz, steps, squeeze_time

    def forward(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        feature, proprio, bsz, steps, squeeze_time = self._flatten_sequence(
            image, proprio)

        flat_feature = feature.reshape(bsz * steps, -1)
        flat_prop = proprio.reshape(bsz * steps, -1)
        image_feat = self.image_encoder(flat_feature)
        prop_feat = self.proprio_encoder(flat_prop)
        fused = self.fusion(torch.cat([image_feat, prop_feat], dim=-1))
        gru_in = fused.reshape(bsz, steps, -1)

        gru_out, hidden_out = self.gru(gru_in, hidden)
        features = self.trunk(gru_out.reshape(bsz * steps, -1))
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = action.reshape(bsz, steps, -1)
        log_prob = log_prob.reshape(bsz, steps, -1)
        mean = mean.reshape(bsz, steps, -1)
        gru_states = gru_out.reshape(bsz, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]
        return action, log_prob, mean, hidden_out, gru_states

    @torch.no_grad()
    def deterministic_action(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        action, _, _, _, _ = self.forward(image, proprio, deterministic=True)
        return action


class FrozenSoloResidualVisionActor(nn.Module):
    """Frozen state-solo actor plus trainable camera residual correction.

    The frozen actor keeps the proven solo policy intact. The trainable branch
    sees camera features, the same base observation, and the frozen base action,
    then learns a small gated residual in action space.
    """

    def __init__(
        self,
        base_obs_dim: int,
        action_dim: int,
        solo_hidden_dim: int = 2048,
        solo_num_layers: int = 4,
        solo_actor_dropout: float = 0.0,
        image_channels: int = 3,
        image_feat_dim: int = 512,
        residual_hidden_dim: int = 512,
        residual_num_layers: int = 2,
        steer_residual_scale: float = 0.2,
        accel_residual_scale: float = 0.3,
        gate_init_bias: float = -6.0,
        residual_gate_mode: str = 'learned',
        residual_moe_experts: int = 1,
        weight_init: str = 'orthogonal',
        freeze_encoder: bool = False,
        feature_input_dim: int = 0,
    ):
        super().__init__()
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        self.image_channels = int(image_channels)
        self.image_feat_dim = int(image_feat_dim)
        self.feature_input_dim = int(feature_input_dim)
        self.feature_mode = self.feature_input_dim > 0
        self.residual_gate_mode = str(residual_gate_mode)
        if self.residual_gate_mode not in {'learned', 'none'}:
            raise ValueError(
                f'unknown residual_gate_mode={self.residual_gate_mode!r}')
        self.residual_moe_experts = max(1, int(residual_moe_experts))

        self.solo_actor = Actor(
            obs_dim=self.base_obs_dim,
            action_dim=self.action_dim,
            hidden_dim=int(solo_hidden_dim),
            num_layers=int(solo_num_layers),
            weight_init=weight_init,
            dropout=float(solo_actor_dropout),
        )
        self.solo_actor.requires_grad_(False)
        self.solo_actor.eval()
        self._solo_actor_kind = 'mlp'
        self._solo_zero_ghost_dim = 0
        self.register_buffer(
            '_solo_keep_idx',
            torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        if self.feature_mode:
            self.image_encoder = VisionFeatureAdapter(
                in_dim=self.feature_input_dim,
                out_dim=self.image_feat_dim,
            )
        else:
            self.image_encoder = SmallCNNEncoder(
                in_channels=self.image_channels,
                out_dim=self.image_feat_dim,
            )
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.image_encoder.requires_grad_(False)

        residual_in_dim = self.image_feat_dim + self.base_obs_dim + self.action_dim
        self.residual_trunk = _build_mlp(
            residual_in_dim,
            int(residual_hidden_dim),
            int(residual_num_layers),
            dropout=0.0,
        )
        if self.residual_moe_experts > 1:
            self.residual_mean_heads = nn.ModuleList([
                nn.Linear(int(residual_hidden_dim), self.action_dim)
                for _ in range(self.residual_moe_experts)
            ])
            self.residual_log_std_heads = nn.ModuleList([
                nn.Linear(int(residual_hidden_dim), self.action_dim)
                for _ in range(self.residual_moe_experts)
            ])
            self.moe_router_head = nn.Linear(
                int(residual_hidden_dim), self.residual_moe_experts)
        else:
            self.residual_mean_head = nn.Linear(int(residual_hidden_dim), self.action_dim)
            self.residual_log_std_head = nn.Linear(int(residual_hidden_dim), self.action_dim)
        self.gate_head = nn.Linear(int(residual_hidden_dim), self.action_dim)
        # Optional pretrained-exists gate. When loaded + frozen, this Linear
        # mirrors the exists_head produced by ``pretrain_opp_localizer.py`` and
        # acts as the gate (sigmoid of its scalar logit, broadcast to all
        # action axes). Initialised disabled — caller must populate after
        # construction via ``load_pretrained_exists_gate``.
        self.exists_gate_head = nn.Linear(self.image_feat_dim, 1)
        self._use_pretrained_gate = False
        self._exists_gate_frozen = False

        residual_scale = torch.full((self.action_dim,), float(accel_residual_scale))
        if self.action_dim >= 1:
            residual_scale[0] = float(steer_residual_scale)
        self.register_buffer('residual_scale', residual_scale)
        self.gate_init_bias = float(gate_init_bias)
        self._init_trainable(weight_init)

    def _init_trainable(self, weight_init: str) -> None:
        _init_weights(self.image_encoder, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.residual_trunk, weight_init, output_gain=math.sqrt(2))
        if self.residual_moe_experts > 1:
            for head in self.residual_mean_heads:
                nn.init.orthogonal_(head.weight, gain=1e-4)
                nn.init.zeros_(head.bias)
            for head in self.residual_log_std_heads:
                nn.init.zeros_(head.weight)
                nn.init.constant_(head.bias, -2.0)
            nn.init.zeros_(self.moe_router_head.weight)
            nn.init.zeros_(self.moe_router_head.bias)
        else:
            nn.init.orthogonal_(self.residual_mean_head.weight, gain=1e-4)
            nn.init.zeros_(self.residual_mean_head.bias)
            nn.init.zeros_(self.residual_log_std_head.weight)
            nn.init.constant_(self.residual_log_std_head.bias, -2.0)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, self.gate_init_bias)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep Dropout/BatchNorm semantics of the imported solo policy stable.
        self.solo_actor.eval()
        return self

    def load_solo_checkpoint(self, path: str, strict: bool = True) -> dict:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        actor_state = ckpt.get('actor', ckpt)
        if (
            'ego_proj.0.weight' in actor_state
            and 'ghost_encoder.phi.0.weight' in actor_state
        ):
            info = self._load_deepsets_zero_ghost_checkpoint(
                actor_state,
                ckpt.get('config_snapshot', {}),
                strict=strict,
            )
            info['checkpoint_config'] = ckpt.get('config_snapshot', {})
            return info
        missing, unexpected = self.solo_actor.load_state_dict(actor_state, strict=strict)
        self.solo_actor.requires_grad_(False)
        self.solo_actor.eval()
        return {
            'missing_keys': list(missing),
            'unexpected_keys': list(unexpected),
            'solo_actor_kind': self._solo_actor_kind,
            'checkpoint_config': ckpt.get('config_snapshot', {}),
        }

    def _load_deepsets_zero_ghost_checkpoint(
        self,
        actor_state: dict,
        snapshot: dict,
        *,
        strict: bool,
    ) -> dict:
        """Load a DeepSets 1vN actor as the frozen zero-opponent base policy."""
        ego_dim = int(actor_state['ego_proj.0.weight'].shape[1])
        ego_proj_dim = int(actor_state['ego_proj.0.weight'].shape[0])
        slot_dim = int(actor_state['ghost_encoder.phi.0.weight'].shape[1])
        phi_hidden = int(actor_state['ghost_encoder.phi.0.weight'].shape[0])
        phi_layers = len([
            k for k in actor_state
            if k.startswith('ghost_encoder.phi.') and k.endswith('.weight')
        ])
        ghost_proj_dim = int(actor_state['ghost_encoder.proj.weight'].shape[0])
        hidden_dim = int(actor_state['mean_head.weight'].shape[1])
        num_layers = len([
            k for k in actor_state
            if k.startswith('trunk.') and k.endswith('.weight')
        ])
        full_obs_dim = int(snapshot.get('obs_dim', 0) or 0)
        # Current multi-ghost actor strips 8 tire-related ego features:
        # full critic obs 708 -> actor obs 700 = 574 ego + 126 ghost.
        if full_obs_dim and full_obs_dim - 8 > ego_dim:
            actor_obs_dim = full_obs_dim - 8
            ghost_dim = int(actor_obs_dim - ego_dim)
        else:
            ghost_dim = 14 * slot_dim
        if ghost_dim <= 0 or ghost_dim % slot_dim != 0:
            raise ValueError(
                f'cannot infer DeepSets ghost_dim={ghost_dim} slot_dim={slot_dim}'
            )
        n_slots = ghost_dim // slot_dim
        self.solo_actor = DeepSetsActor(
            obs_dim=ego_dim + ghost_dim,
            action_dim=self.action_dim,
            ego_dim=ego_dim,
            ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim,
            ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden,
            phi_layers=phi_layers,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            weight_init='orthogonal',
            dropout=float(snapshot.get('actor_dropout', 0.0) or 0.0),
            n_slots=n_slots,
            slot_dim=slot_dim,
        )
        missing, unexpected = self.solo_actor.load_state_dict(actor_state, strict=strict)
        self.solo_actor.requires_grad_(False)
        self.solo_actor.eval()
        self._solo_actor_kind = 'deepsets_zero_ghost'
        self._solo_zero_ghost_dim = int(ghost_dim)
        if self.base_obs_dim == ego_dim:
            keep_idx = torch.arange(ego_dim, dtype=torch.long)
        elif self.base_obs_dim == ego_dim + 8:
            from morai_rl.features import NON_TIRE_OBS_INDICES

            keep_idx = torch.as_tensor(NON_TIRE_OBS_INDICES, dtype=torch.long)
            if int(keep_idx.numel()) != ego_dim:
                raise ValueError(
                    f'NON_TIRE_OBS_INDICES={keep_idx.numel()} != ego_dim={ego_dim}'
                )
        else:
            raise ValueError(
                f'cannot map base_obs_dim={self.base_obs_dim} to DeepSets ego_dim={ego_dim}'
            )
        self._solo_keep_idx = keep_idx
        return {
            'missing_keys': list(missing),
            'unexpected_keys': list(unexpected),
            'solo_actor_kind': self._solo_actor_kind,
            'deepsets_ego_dim': ego_dim,
            'deepsets_ghost_dim': ghost_dim,
            'deepsets_n_slots': n_slots,
            'deepsets_slot_dim': slot_dim,
        }

    def _solo_input(self, flat_prop: torch.Tensor) -> torch.Tensor:
        if self._solo_actor_kind != 'deepsets_zero_ghost':
            return flat_prop
        keep_idx = self._solo_keep_idx.to(device=flat_prop.device)
        ego = flat_prop.index_select(-1, keep_idx)
        zeros = torch.zeros(
            ego.shape[0],
            int(self._solo_zero_ghost_dim),
            device=flat_prop.device,
            dtype=flat_prop.dtype,
        )
        return torch.cat([ego, zeros], dim=-1)

    def load_pretrained_adapter(self, path: str, freeze_gate: bool = True,
                                freeze_adapter: bool = False) -> dict:
        """Load weights from ``pretrain_opp_localizer.py`` checkpoint.

        Loads the adapter MLP (``image_encoder``) and wires the pretrained
        ``exists_head`` to ``self.exists_gate_head`` so the residual policy
        can use it as a deterministic gate. If ``freeze_gate`` is True,
        the gate path stops gradients (recommended for BC).
        """
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        info: dict = {}
        if 'adapter_state_dict' in ckpt:
            missing, unexpected = self.image_encoder.load_state_dict(
                ckpt['adapter_state_dict'], strict=False)
            info['adapter_missing'] = list(missing)
            info['adapter_unexpected'] = list(unexpected)
            if freeze_adapter:
                self.image_encoder.requires_grad_(False)
        if 'exists_head_state_dict' in ckpt:
            missing, unexpected = self.exists_gate_head.load_state_dict(
                ckpt['exists_head_state_dict'], strict=False)
            info['exists_missing'] = list(missing)
            info['exists_unexpected'] = list(unexpected)
            self._use_pretrained_gate = True
            if freeze_gate:
                self.exists_gate_head.requires_grad_(False)
                self._exists_gate_frozen = True
        return info

    def _flatten_sequence(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
        squeeze_time = False
        if self.feature_mode:
            # Pre-extracted vision feature: shape (B, F) or (B, T, F).
            if image.ndim == 2:
                image = image.unsqueeze(1)
                proprio = proprio.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 3:
                raise ValueError(
                    f'expected feature shape (B,T,F) or (B,F), got {tuple(image.shape)}'
                )
            if image.shape[-1] != self.feature_input_dim:
                raise ValueError(
                    f'feature dim mismatch: expected {self.feature_input_dim}, got {image.shape[-1]}'
                )
        else:
            if image.ndim == 4:
                image = image.unsqueeze(1)
                proprio = proprio.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 5:
                raise ValueError(
                    f'expected image shape (B,T,C,H,W) or (B,C,H,W), got {tuple(image.shape)}'
                )
            if image.shape[2] != self.image_channels:
                raise ValueError(
                    f'image channel mismatch: expected {self.image_channels}, got {image.shape[2]}'
                )
        if proprio.ndim != 3:
            raise ValueError(
                f'expected proprio shape (B,T,P) or (B,P), got {tuple(proprio.shape)}'
            )
        if image.shape[0] != proprio.shape[0] or image.shape[1] != proprio.shape[1]:
            raise ValueError(
                f'image/proprio batch-time mismatch: {tuple(image.shape)} vs {tuple(proprio.shape)}'
            )
        if proprio.shape[-1] != self.base_obs_dim:
            raise ValueError(
                f'base obs dim mismatch: expected {self.base_obs_dim}, got {proprio.shape[-1]}'
            )

        bsz, steps = image.shape[:2]
        return image, proprio, bsz, steps, squeeze_time

    def forward(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        del hidden
        image, proprio, bsz, steps, squeeze_time = self._flatten_sequence(image, proprio)

        flat_image = image.reshape(bsz * steps, *image.shape[2:])
        flat_prop = proprio.reshape(bsz * steps, -1)

        self.solo_actor.eval()
        with torch.no_grad():
            base_action, _, _ = self.solo_actor(
                self._solo_input(flat_prop),
                deterministic=True,
            )
        base_action_ctx = base_action.detach()

        image_feat = self.image_encoder(flat_image)
        residual_input = torch.cat([image_feat, flat_prop, base_action_ctx], dim=-1)
        features = self.residual_trunk(residual_input)
        router_weights = None
        if self.residual_moe_experts > 1:
            residual_means = torch.stack(
                [head(features) for head in self.residual_mean_heads],
                dim=1,
            )
            residual_log_stds = torch.stack(
                [head(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
                 for head in self.residual_log_std_heads],
                dim=1,
            )
            router_logits = self.moe_router_head(features)
            router_weights = torch.softmax(router_logits, dim=-1)
            if deterministic:
                expert_actions = torch.tanh(residual_means)
            else:
                residual_stds = residual_log_stds.exp()
                expert_actions = torch.tanh(
                    Normal(residual_means, residual_stds).rsample())
            residual_action = torch.sum(
                router_weights.unsqueeze(-1) * expert_actions,
                dim=1,
            )
            residual_mean = torch.sum(
                router_weights.unsqueeze(-1) * residual_means,
                dim=1,
            )
            residual_log_prob = torch.zeros(
                residual_action.shape[0], 1,
                device=residual_action.device,
                dtype=residual_action.dtype,
            )
        else:
            residual_mean = self.residual_mean_head(features)
            residual_log_std = self.residual_log_std_head(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
            residual_std = residual_log_std.exp()

            dist = Normal(residual_mean, residual_std)
            residual_pre = residual_mean if deterministic else dist.rsample()
            residual_action = torch.tanh(residual_pre)
            residual_log_prob = dist.log_prob(residual_pre)
            residual_log_prob -= torch.log(1.0 - residual_action.pow(2) + 1e-6)
            residual_log_prob = residual_log_prob.sum(dim=-1, keepdim=True)

        if self.residual_gate_mode == 'none':
            gate = torch.ones_like(residual_action)
        elif self._use_pretrained_gate:
            # gate = sigmoid(pretrained exists logit), shared across action axes.
            if self._exists_gate_frozen:
                with torch.no_grad():
                    gate_logit = self.exists_gate_head(image_feat)
            else:
                gate_logit = self.exists_gate_head(image_feat)
            gate = torch.sigmoid(gate_logit).expand(-1, self.action_dim)
        else:
            gate = torch.sigmoid(self.gate_head(features))
        correction = gate * self.residual_scale.view(1, -1) * residual_action
        action = torch.clamp(base_action_ctx + correction, -1.0, 1.0)

        action = action.reshape(bsz, steps, -1)
        residual_log_prob = residual_log_prob.reshape(bsz, steps, -1)
        residual_mean = residual_mean.reshape(bsz, steps, -1)
        base_action_ctx = base_action_ctx.reshape(bsz, steps, -1)
        residual_action = residual_action.reshape(bsz, steps, -1)
        correction = correction.reshape(bsz, steps, -1)
        gate = gate.reshape(bsz, steps, -1)

        aux = {
            'base_action': base_action_ctx,
            'residual_action': residual_action,
            'correction': correction,
            'gate': gate,
        }
        if router_weights is not None:
            aux['router_weights'] = router_weights.reshape(
                bsz, steps, self.residual_moe_experts)
        if squeeze_time:
            action = action[:, 0]
            residual_log_prob = residual_log_prob[:, 0]
            residual_mean = residual_mean[:, 0]
            aux = {k: v[:, 0] for k, v in aux.items()}
        return action, residual_log_prob, residual_mean, None, aux

    @torch.no_grad()
    def deterministic_action(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        action, _, _, _, _ = self.forward(image, proprio, deterministic=True)
        return action


class AsymmetricTwinQuantileCritic(nn.Module):
    """Privileged numeric critic with the same QR structure as state QR-SAC."""

    def __init__(
        self,
        critic_obs_dim: int,
        action_dim: int,
        hidden_dim: int = 2048,
        num_quantiles: int = 32,
        num_layers: int = 4,
        weight_init: str = 'orthogonal',
        use_layernorm: bool = False,
    ):
        super().__init__()
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.num_quantiles = int(num_quantiles)
        self.q1 = QuantileCritic(
            self.critic_obs_dim,
            self.action_dim,
            hidden_dim,
            self.num_quantiles,
            num_layers,
            weight_init,
            use_layernorm=use_layernorm,
        )
        self.q2 = QuantileCritic(
            self.critic_obs_dim,
            self.action_dim,
            hidden_dim,
            self.num_quantiles,
            num_layers,
            weight_init,
            use_layernorm=use_layernorm,
        )
        taus = torch.arange(self.num_quantiles, dtype=torch.float32) / self.num_quantiles
        taus = taus + 0.5 / self.num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, critic_obs: torch.Tensor, action: torch.Tensor):
        if critic_obs.shape[-1] != self.critic_obs_dim:
            raise ValueError(
                f'critic obs dim mismatch: expected {self.critic_obs_dim}, got {critic_obs.shape[-1]}'
            )
        if action.shape[-1] != self.action_dim:
            raise ValueError(
                f'action dim mismatch: expected {self.action_dim}, got {action.shape[-1]}'
            )
        return self.q1(critic_obs, action), self.q2(critic_obs, action)

    def q_mean(self, critic_obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(critic_obs, action)
        return torch.min(q1.mean(dim=-1), q2.mean(dim=-1))
