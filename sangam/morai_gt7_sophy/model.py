import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from gtsophy_sac.model import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    QuantileCritic,
    _build_mlp,
    _init_weights,
)
from morai_gt7_sophy.encoder import CameraCNN, MultiCameraEncoder

STRUCTURED_EGO_DIM = 22
STRUCTURED_TRACK_REL_DIM = 7
STRUCTURED_LOOKAHEAD_DIM = 540
STRUCTURED_CONTEXT_FLAG_DIM = 4
STRUCTURED_BASE_OBS_DIM = (
    STRUCTURED_EGO_DIM
    + STRUCTURED_TRACK_REL_DIM
    + STRUCTURED_LOOKAHEAD_DIM
    + STRUCTURED_CONTEXT_FLAG_DIM
)
STRUCTURED_MAP_POINTS = 60
STRUCTURED_MAP_POINT_DIM = 9
STRUCTURED_LOCAL_DIM = (
    STRUCTURED_EGO_DIM + STRUCTURED_TRACK_REL_DIM + STRUCTURED_CONTEXT_FLAG_DIM
)
STRUCTURED_AUX_TARGET_DIM = 10


def _build_ln_mlp(input_dim, hidden_dims):
    layers = []
    prev = int(input_dim)
    for hidden in hidden_dims:
        hidden = int(hidden)
        layers.append(nn.Linear(prev, hidden))
        layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU())
        prev = hidden
    return nn.Sequential(*layers)


class GT7SophyVisionActor(nn.Module):
    """GT7-Sophy-style actor on top of the MORAI SIM camera inputs."""

    def __init__(
        self,
        proprio_dim,
        action_dim,
        n_cameras=1,
        img_h=120,
        img_w=160,
        image_feat_dim=512,
        fused_dim=512,
        gru_hidden_dim=512,
        hidden_dim=2048,
        num_layers=4,
        weight_init="orthogonal",
        dropout=0.1,
    ):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.n_cameras = int(n_cameras)

        if self.n_cameras == 1:
            self.image_encoder = CameraCNN(
                in_channels=3,
                img_h=img_h,
                img_w=img_w,
                out_dim=fused_dim,
            )
            enc_out_dim = fused_dim
        else:
            self.image_encoder = MultiCameraEncoder(
                n_cameras=self.n_cameras,
                img_h=img_h,
                img_w=img_w,
                cnn_out_dim=image_feat_dim,
                fused_dim=fused_dim,
                shared_weights=True,
            )
            enc_out_dim = fused_dim

        self.gru = nn.GRU(
            input_size=enc_out_dim + self.proprio_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.trunk = _build_mlp(
            gru_hidden_dim,
            hidden_dim,
            num_layers,
            dropout=dropout,
        )
        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if weight_init == "orthogonal":
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == "xavier":
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def _normalize_inputs(self, image, proprio):
        squeeze_time = False

        if image.ndim == 4:
            image = image.unsqueeze(1)
            proprio = proprio.unsqueeze(1)
            squeeze_time = True
        elif image.ndim == 5 and self.n_cameras > 1 and image.shape[1] == self.n_cameras:
            image = image.unsqueeze(1)
            proprio = proprio.unsqueeze(1)
            squeeze_time = True

        if self.n_cameras == 1:
            if image.ndim != 5:
                raise ValueError(
                    f"expected image shape (B,T,C,H,W) or (B,C,H,W), got {tuple(image.shape)}"
                )
        else:
            if image.ndim != 6:
                raise ValueError(
                    f"expected multi-camera shape (B,T,N,C,H,W), got {tuple(image.shape)}"
                )

        if proprio.ndim != 3:
            raise ValueError(
                f"expected proprio shape (B,T,P) or (B,P), got {tuple(proprio.shape)}"
            )
        return image, proprio, squeeze_time

    def forward(self, image, proprio, hidden=None, deterministic=False):
        image, proprio, squeeze_time = self._normalize_inputs(image, proprio)
        batch_size, steps = image.shape[:2]

        enc = self.image_encoder(image.reshape(batch_size * steps, *image.shape[2:]))
        enc = enc.reshape(batch_size, steps, -1)

        gru_in = torch.cat([enc, proprio], dim=-1)
        gru_out, hidden_out = self.gru(gru_in, hidden)

        features = self.trunk(gru_out.reshape(batch_size * steps, -1))
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = action.reshape(batch_size, steps, -1)
        log_prob = log_prob.reshape(batch_size, steps, -1)
        mean = mean.reshape(batch_size, steps, -1)
        gru_features = gru_out.reshape(batch_size, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]
            gru_features = gru_features[:, 0:1]

        return action, log_prob, mean, hidden_out, gru_features


class TeacherStateHybridVisionActor(nn.Module):
    """Teacher-state actor with an additive camera residual branch.

    The numeric path keeps the state-based actor structure so compatible
    teacher weights can be copied directly. The image path starts as an exact
    zero residual and only adds information on top of the teacher policy.
    """

    def __init__(
        self,
        obs_dim,
        action_dim,
        n_cameras=1,
        img_h=120,
        img_w=160,
        image_feat_dim=512,
        hidden_dim=2048,
        num_layers=4,
        weight_init="orthogonal",
        dropout=0.1,
        social_branch_enabled=False,
        base_obs_dim=573,
        social_obs_dim=36,
        social_hidden_dim=256,
        social_num_layers=2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.n_cameras = int(n_cameras)
        self.social_branch_enabled = bool(social_branch_enabled)
        self.base_obs_dim = int(base_obs_dim)
        self.social_obs_dim = int(social_obs_dim)
        self.implicit_zero_social = False

        if self.n_cameras == 1:
            self.image_encoder = CameraCNN(
                in_channels=3,
                img_h=img_h,
                img_w=img_w,
                out_dim=image_feat_dim,
            )
            enc_out_dim = image_feat_dim
        else:
            self.image_encoder = MultiCameraEncoder(
                n_cameras=self.n_cameras,
                img_h=img_h,
                img_w=img_w,
                cnn_out_dim=image_feat_dim,
                fused_dim=image_feat_dim,
                shared_weights=True,
            )
            enc_out_dim = image_feat_dim

        if self.social_branch_enabled:
            social_total_dim = self.base_obs_dim + self.social_obs_dim
            if self.obs_dim == self.base_obs_dim:
                self.implicit_zero_social = True
            elif social_total_dim != self.obs_dim:
                raise ValueError(
                    "TeacherStateHybridVisionActor obs split mismatch: "
                    f"{self.base_obs_dim} or {social_total_dim}!={self.obs_dim}"
                )
            self.base_trunk = _build_mlp(
                self.base_obs_dim,
                hidden_dim,
                num_layers,
                dropout=dropout,
            )
            self.social_trunk = _build_mlp(
                self.social_obs_dim,
                social_hidden_dim,
                social_num_layers,
            )
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim + social_hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            _init_weights(self.base_trunk, weight_init, output_gain=math.sqrt(2))
            _init_weights(self.social_trunk, weight_init, output_gain=math.sqrt(2))
            _init_weights(self.fusion, weight_init, output_gain=math.sqrt(2))
        else:
            self.trunk = _build_mlp(
                self.obs_dim,
                hidden_dim,
                num_layers,
                dropout=dropout,
            )
            _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))

        # Zero-init keeps the exact teacher policy until the residual branch learns.
        self.image_adapter = nn.Linear(enc_out_dim, hidden_dim)
        nn.init.zeros_(self.image_adapter.weight)
        nn.init.zeros_(self.image_adapter.bias)

        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)
        if weight_init == "orthogonal":
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == "xavier":
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def _normalize_inputs(self, image, obs):
        if self.n_cameras == 1 and image.ndim == 5 and image.shape[1] == 1:
            image = image[:, 0]
        if self.n_cameras == 1:
            if image.ndim != 4:
                raise ValueError(
                    f"expected image shape (B,C,H,W), got {tuple(image.shape)}"
                )
        else:
            if image.ndim == 6 and image.shape[1] == 1:
                image = image[:, 0]
            if image.ndim != 5:
                raise ValueError(
                    f"expected multi-camera shape (B,N,C,H,W), got {tuple(image.shape)}"
                )

        if obs.ndim == 3 and obs.shape[1] == 1:
            obs = obs[:, 0]
        if obs.ndim != 2:
            raise ValueError(
                f"expected numeric obs shape (B,P), got {tuple(obs.shape)}"
            )
        return image, obs

    def _encode_numeric(self, obs):
        if self.social_branch_enabled:
            base = obs[..., :self.base_obs_dim]
            if self.implicit_zero_social:
                social = obs.new_zeros(*obs.shape[:-1], self.social_obs_dim)
            else:
                social = obs[
                    ..., self.base_obs_dim:self.base_obs_dim + self.social_obs_dim
                ]
            base_h = self.base_trunk(base)
            social_h = self.social_trunk(social)
            return self.fusion(torch.cat([base_h, social_h], dim=-1))
        return self.trunk(obs)

    def forward(self, image, obs, deterministic=False):
        image, obs = self._normalize_inputs(image, obs)
        enc = self.image_encoder(image)
        numeric_h = self._encode_numeric(obs)
        fused_h = numeric_h + self.image_adapter(enc)
        mean = self.mean_head(fused_h)
        log_std = self.log_std_head(fused_h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class TeacherStateRecurrentHybridVisionActor(nn.Module):
    """Teacher-state actor with a recurrent camera residual branch."""

    def __init__(
        self,
        obs_dim,
        action_dim,
        n_cameras=1,
        img_h=120,
        img_w=160,
        image_feat_dim=512,
        gru_hidden_dim=512,
        hidden_dim=2048,
        num_layers=4,
        weight_init="orthogonal",
        dropout=0.1,
        social_branch_enabled=False,
        base_obs_dim=573,
        social_obs_dim=36,
        social_hidden_dim=256,
        social_num_layers=2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.n_cameras = int(n_cameras)
        self.social_branch_enabled = bool(social_branch_enabled)
        self.base_obs_dim = int(base_obs_dim)
        self.social_obs_dim = int(social_obs_dim)
        self.implicit_zero_social = False

        if self.n_cameras == 1:
            self.image_encoder = CameraCNN(
                in_channels=3,
                img_h=img_h,
                img_w=img_w,
                out_dim=image_feat_dim,
            )
            enc_out_dim = image_feat_dim
        else:
            self.image_encoder = MultiCameraEncoder(
                n_cameras=self.n_cameras,
                img_h=img_h,
                img_w=img_w,
                cnn_out_dim=image_feat_dim,
                fused_dim=image_feat_dim,
                shared_weights=True,
            )
            enc_out_dim = image_feat_dim

        if self.social_branch_enabled:
            social_total_dim = self.base_obs_dim + self.social_obs_dim
            if self.obs_dim == self.base_obs_dim:
                self.implicit_zero_social = True
            elif social_total_dim != self.obs_dim:
                raise ValueError(
                    "TeacherStateRecurrentHybridVisionActor obs split mismatch: "
                    f"{self.base_obs_dim} or {social_total_dim}!={self.obs_dim}"
                )
            self.base_trunk = _build_mlp(
                self.base_obs_dim,
                hidden_dim,
                num_layers,
                dropout=dropout,
            )
            self.social_trunk = _build_mlp(
                self.social_obs_dim,
                social_hidden_dim,
                social_num_layers,
            )
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim + social_hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            _init_weights(self.base_trunk, weight_init, output_gain=math.sqrt(2))
            _init_weights(self.social_trunk, weight_init, output_gain=math.sqrt(2))
            _init_weights(self.fusion, weight_init, output_gain=math.sqrt(2))
        else:
            self.trunk = _build_mlp(
                self.obs_dim,
                hidden_dim,
                num_layers,
                dropout=dropout,
            )
            _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))

        self.image_gru = nn.GRU(
            input_size=enc_out_dim,
            hidden_size=int(gru_hidden_dim),
            num_layers=1,
            batch_first=True,
        )

        # Zero-init keeps the exact teacher policy until the residual branch learns.
        self.image_adapter = nn.Linear(int(gru_hidden_dim), hidden_dim)
        nn.init.zeros_(self.image_adapter.weight)
        nn.init.zeros_(self.image_adapter.bias)

        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)
        if weight_init == "orthogonal":
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == "xavier":
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def _normalize_inputs(self, image, obs):
        squeeze_time = False

        if self.n_cameras == 1:
            if image.ndim == 4:
                image = image.unsqueeze(1)
                if obs.ndim == 2:
                    obs = obs.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 5:
                raise ValueError(
                    f"expected image shape (B,T,C,H,W) or (B,C,H,W), got {tuple(image.shape)}"
                )
        else:
            if image.ndim == 5 and image.shape[1] == self.n_cameras:
                image = image.unsqueeze(1)
                if obs.ndim == 2:
                    obs = obs.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 6:
                raise ValueError(
                    f"expected multi-camera shape (B,T,N,C,H,W) or (B,N,C,H,W), got {tuple(image.shape)}"
                )

        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_time = True
        if obs.ndim != 3:
            raise ValueError(
                f"expected numeric obs shape (B,T,P) or (B,P), got {tuple(obs.shape)}"
            )
        if image.shape[0] != obs.shape[0] or image.shape[1] != obs.shape[1]:
            raise ValueError(
                f"image/obs batch mismatch: image={tuple(image.shape)} obs={tuple(obs.shape)}"
            )
        return image, obs, squeeze_time

    def _encode_numeric(self, obs_flat):
        if self.social_branch_enabled:
            base = obs_flat[..., :self.base_obs_dim]
            if self.implicit_zero_social:
                social = obs_flat.new_zeros(*obs_flat.shape[:-1], self.social_obs_dim)
            else:
                social = obs_flat[
                    ..., self.base_obs_dim:self.base_obs_dim + self.social_obs_dim
                ]
            base_h = self.base_trunk(base)
            social_h = self.social_trunk(social)
            return self.fusion(torch.cat([base_h, social_h], dim=-1))
        return self.trunk(obs_flat)

    def forward(self, image, obs, hidden=None, deterministic=False):
        image, obs, squeeze_time = self._normalize_inputs(image, obs)
        batch_size, steps = image.shape[:2]

        enc = self.image_encoder(image.reshape(batch_size * steps, *image.shape[2:]))
        enc = enc.reshape(batch_size, steps, -1)
        gru_out, hidden_out = self.image_gru(enc, hidden)

        numeric_h = self._encode_numeric(obs.reshape(batch_size * steps, -1))
        numeric_h = numeric_h.reshape(batch_size, steps, -1)
        fused_h = numeric_h + self.image_adapter(gru_out)

        fused_flat = fused_h.reshape(batch_size * steps, -1)
        mean = self.mean_head(fused_flat)
        log_std = self.log_std_head(fused_flat).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = action.reshape(batch_size, steps, -1)
        log_prob = log_prob.reshape(batch_size, steps, -1)
        mean = mean.reshape(batch_size, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]
            gru_out = gru_out[:, 0:1]

        return action, log_prob, mean, hidden_out, gru_out


class StructuredStateHybridVisionActor(nn.Module):
    """Structured hybrid actor for from-scratch image+map learning.

    The numeric state is not flattened through one giant MLP. Instead, the actor
    encodes:
    - ego/track/context scalars
    - 60 future map points (spatial sequence)
    - image sequence (temporal sequence)

    A small auxiliary head predicts track-local targets from the image memory so
    the vision branch learns geometry instead of behaving like noise.
    """

    def __init__(
        self,
        obs_dim,
        action_dim,
        n_cameras=1,
        img_h=120,
        img_w=160,
        image_feat_dim=512,
        gru_hidden_dim=256,
        branch_hidden_dim=256,
        hidden_dim=2048,
        num_layers=4,
        weight_init="orthogonal",
        dropout=0.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.n_cameras = int(n_cameras)
        self.branch_hidden_dim = int(branch_hidden_dim)
        if self.obs_dim < STRUCTURED_BASE_OBS_DIM:
            raise ValueError(
                f"StructuredStateHybridVisionActor requires obs_dim >= "
                f"{STRUCTURED_BASE_OBS_DIM}, got {self.obs_dim}"
            )

        if self.n_cameras == 1:
            self.image_encoder = CameraCNN(
                in_channels=3,
                img_h=img_h,
                img_w=img_w,
                out_dim=image_feat_dim,
            )
            enc_out_dim = image_feat_dim
        else:
            self.image_encoder = MultiCameraEncoder(
                n_cameras=self.n_cameras,
                img_h=img_h,
                img_w=img_w,
                cnn_out_dim=image_feat_dim,
                fused_dim=image_feat_dim,
                shared_weights=True,
            )
            enc_out_dim = image_feat_dim

        self.image_gru = nn.GRU(
            input_size=enc_out_dim,
            hidden_size=int(gru_hidden_dim),
            num_layers=1,
            batch_first=True,
        )
        self.local_trunk = _build_ln_mlp(
            STRUCTURED_LOCAL_DIM,
            [self.branch_hidden_dim, self.branch_hidden_dim],
        )
        self.map_point_proj = _build_ln_mlp(
            STRUCTURED_MAP_POINT_DIM,
            [self.branch_hidden_dim // 2],
        )
        self.map_gru = nn.GRU(
            input_size=self.branch_hidden_dim // 2,
            hidden_size=self.branch_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        fusion_in_dim = (
            self.branch_hidden_dim + self.branch_hidden_dim + int(gru_hidden_dim)
        )
        self.image_gate = nn.Sequential(
            nn.Linear(fusion_in_dim, int(gru_hidden_dim)),
            nn.Sigmoid(),
        )
        self.map_gate = nn.Sequential(
            nn.Linear(fusion_in_dim, self.branch_hidden_dim),
            nn.Sigmoid(),
        )
        self.fusion_trunk = _build_mlp(
            fusion_in_dim,
            hidden_dim,
            num_layers,
            dropout=dropout,
        )
        self.image_aux_head = nn.Sequential(
            nn.Linear(int(gru_hidden_dim), self.branch_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.branch_hidden_dim, STRUCTURED_AUX_TARGET_DIM),
        )

        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

        _init_weights(self.local_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.map_point_proj, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.fusion_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.image_aux_head, weight_init, output_gain=0.1)
        if weight_init == "orthogonal":
            for module in (self.image_gate, self.map_gate):
                for linear in module.modules():
                    if isinstance(linear, nn.Linear):
                        nn.init.orthogonal_(linear.weight, gain=0.5)
                        nn.init.zeros_(linear.bias)
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == "xavier":
            for module in (self.image_gate, self.map_gate):
                for linear in module.modules():
                    if isinstance(linear, nn.Linear):
                        nn.init.xavier_uniform_(linear.weight, gain=0.5)
                        nn.init.zeros_(linear.bias)
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        # From-scratch structured driving is safer if the initial stochastic
        # policy is narrow rather than tanh-N(0, 1).
        nn.init.constant_(self.log_std_head.bias, -2.0)

    def _normalize_inputs(self, image, obs):
        squeeze_time = False

        if self.n_cameras == 1:
            if image.ndim == 4:
                image = image.unsqueeze(1)
                if obs.ndim == 2:
                    obs = obs.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 5:
                raise ValueError(
                    f"expected image shape (B,T,C,H,W) or (B,C,H,W), got {tuple(image.shape)}"
                )
        else:
            if image.ndim == 5 and image.shape[1] == self.n_cameras:
                image = image.unsqueeze(1)
                if obs.ndim == 2:
                    obs = obs.unsqueeze(1)
                squeeze_time = True
            if image.ndim != 6:
                raise ValueError(
                    f"expected multi-camera shape (B,T,N,C,H,W) or (B,N,C,H,W), got {tuple(image.shape)}"
                )

        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_time = True
        if obs.ndim != 3:
            raise ValueError(
                f"expected numeric obs shape (B,T,P) or (B,P), got {tuple(obs.shape)}"
            )
        if image.shape[0] != obs.shape[0] or image.shape[1] != obs.shape[1]:
            raise ValueError(
                f"image/obs batch mismatch: image={tuple(image.shape)} obs={tuple(obs.shape)}"
            )
        return image, obs, squeeze_time

    def _encode_numeric(self, obs_flat):
        local = torch.cat(
            [
                obs_flat[..., :STRUCTURED_EGO_DIM],
                obs_flat[
                    ...,
                    STRUCTURED_EGO_DIM : STRUCTURED_EGO_DIM + STRUCTURED_TRACK_REL_DIM,
                ],
                obs_flat[
                    ...,
                    STRUCTURED_EGO_DIM
                    + STRUCTURED_TRACK_REL_DIM
                    + STRUCTURED_LOOKAHEAD_DIM : STRUCTURED_BASE_OBS_DIM,
                ],
            ],
            dim=-1,
        )
        local_h = self.local_trunk(local)

        map_flat = obs_flat[
            ...,
            STRUCTURED_EGO_DIM
            + STRUCTURED_TRACK_REL_DIM : STRUCTURED_EGO_DIM
            + STRUCTURED_TRACK_REL_DIM
            + STRUCTURED_LOOKAHEAD_DIM,
        ]
        map_tokens = map_flat.reshape(-1, STRUCTURED_MAP_POINTS, STRUCTURED_MAP_POINT_DIM)
        map_proj = self.map_point_proj(map_tokens.reshape(-1, STRUCTURED_MAP_POINT_DIM))
        map_proj = map_proj.reshape(-1, STRUCTURED_MAP_POINTS, self.branch_hidden_dim // 2)
        _, map_hidden = self.map_gru(map_proj)
        map_h = map_hidden[-1]
        return local_h, map_h

    def forward(self, image, obs, hidden=None, deterministic=False):
        image, obs, squeeze_time = self._normalize_inputs(image, obs)
        batch_size, steps = image.shape[:2]

        enc = self.image_encoder(image.reshape(batch_size * steps, *image.shape[2:]))
        enc = enc.reshape(batch_size, steps, -1)
        image_seq, hidden_out = self.image_gru(enc, hidden)

        obs_flat = obs.reshape(batch_size * steps, -1)
        local_h, map_h = self._encode_numeric(obs_flat)
        image_flat = image_seq.reshape(batch_size * steps, -1)
        fusion_in = torch.cat([local_h, map_h, image_flat], dim=-1)
        gated_map = self.map_gate(fusion_in) * map_h
        gated_image = self.image_gate(fusion_in) * image_flat
        fused_h = self.fusion_trunk(torch.cat([local_h, gated_map, gated_image], dim=-1))

        mean = self.mean_head(fused_h)
        log_std = self.log_std_head(fused_h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        aux_pred = self.image_aux_head(image_flat)

        action = action.reshape(batch_size, steps, -1)
        log_prob = log_prob.reshape(batch_size, steps, -1)
        mean = mean.reshape(batch_size, steps, -1)
        aux_pred = aux_pred.reshape(batch_size, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]
            image_seq = image_seq[:, 0:1]
            aux_pred = aux_pred[:, 0]

        return action, log_prob, mean, hidden_out, image_seq, aux_pred


class GT7SophyAsymmetricTwinQuantileCritic(nn.Module):
    """Asymmetric critic over privileged numeric observations only."""

    def __init__(
        self,
        critic_obs_dim,
        action_dim,
        hidden_dim=2048,
        num_quantiles=32,
        num_layers=4,
        weight_init="orthogonal",
        use_layernorm=False,
    ):
        super().__init__()
        self.q1 = QuantileCritic(
            critic_obs_dim,
            action_dim,
            hidden_dim,
            num_quantiles,
            num_layers,
            weight_init,
            use_layernorm=use_layernorm,
        )
        self.q2 = QuantileCritic(
            critic_obs_dim,
            action_dim,
            hidden_dim,
            num_quantiles,
            num_layers,
            weight_init,
            use_layernorm=use_layernorm,
        )
        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer("taus", taus)

    def forward(self, critic_obs, action):
        return self.q1(critic_obs, action), self.q2(critic_obs, action)
