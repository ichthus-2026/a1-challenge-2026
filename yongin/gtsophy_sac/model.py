"""
GT Sophy QR-SAC Model

Actor: Squashed Gaussian policy (Tanh)
Critic: Twin Quantile-Regression Q-networks (32 quantiles each)

v31: GT Sophy-faithful scaling — 4 hidden layers × 2048 units, orthogonal init
Phase 1: Ego-only (31-dim obs → 2-dim action)
Phase 2+: Ego trunk (frozen) + Opponent encoder + Gated fusion (extensible)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def _build_mlp(in_dim, hidden_dim, num_layers, out_dim=None,
               use_layernorm=False, dropout=0.0):
    """Build a variable-depth MLP with ReLU activations.

    Args:
        in_dim: input dimension
        hidden_dim: hidden layer width
        num_layers: number of hidden layers
        out_dim: if provided, append a final linear layer (no activation)
        use_layernorm: if True, add LayerNorm after each Linear (before ReLU)
        dropout: if > 0, add Dropout after ReLU

    Returns:
        nn.Sequential
    """
    layers = []
    d = in_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(d, hidden_dim))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = hidden_dim
    if out_dim is not None:
        layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _init_weights(module, method='orthogonal', output_gain=0.01):
    """Apply weight initialization to a module.

    Args:
        module: nn.Module to initialize
        method: 'orthogonal', 'xavier', or 'default' (skip)
        output_gain: gain for the last linear layer (smaller = more stable init)
    """
    if method == 'default':
        return

    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    if not linears:
        return

    for m in linears[:-1]:  # hidden layers
        if method == 'orthogonal':
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))  # ReLU gain
        elif method == 'xavier':
            nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)

    # Last linear layer: smaller init for stability
    last = linears[-1]
    if method == 'orthogonal':
        nn.init.orthogonal_(last.weight, gain=output_gain)
    elif method == 'xavier':
        nn.init.xavier_uniform_(last.weight, gain=output_gain)
    nn.init.zeros_(last.bias)


class DeepSetsGhostEncoder(nn.Module):
    """Permutation-invariant encoder for the 14-slot ghost obs.

    Each slot (9 dims: long_diff, lat_diff, rel_v_long, rel_v_lat, rel_x,
    rel_y, ttc, rel_yaw, exists) goes through a SHARED phi MLP, then we
    take a mask-aware mean pool using the `exists` bit. Empty slots do not
    contribute to the pooled embedding, so the encoder is invariant to the
    arbitrary slot ordering produced by abs(long_diff) sort.
    """

    def __init__(self, slot_dim=9, n_slots=14, phi_hidden=256,
                 phi_layers=2, output_dim=1024, weight_init='orthogonal'):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.n_slots = int(n_slots)
        self.exists_idx = 8  # exists bit position within each slot

        # Shared phi MLP applied to every slot (B*N, slot_dim) → (B*N, phi_hidden)
        self.phi = _build_mlp(self.slot_dim, int(phi_hidden), int(phi_layers),
                              dropout=0.0)
        self.proj = nn.Linear(int(phi_hidden), int(output_dim))
        _init_weights(self.phi, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.proj.weight, gain=math.sqrt(2))
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(self.proj.weight, gain=math.sqrt(2))
        nn.init.zeros_(self.proj.bias)

    def forward(self, ghost_obs):
        """ghost_obs: (B, n_slots * slot_dim) — flat input."""
        B = ghost_obs.shape[0]
        slots = ghost_obs.view(B, self.n_slots, self.slot_dim)  # (B, N, S)
        exists = slots[..., self.exists_idx:self.exists_idx + 1]  # (B, N, 1)
        embed = self.phi(slots)                                   # (B, N, H)
        # Mask-aware mean: empty slots zero-out before pooling. Add 1e-3 to
        # the denominator so 1v0 (all-empty) yields a deterministic zero
        # vector instead of NaN.
        embed_masked = embed * exists
        n_active = exists.sum(dim=1).clamp(min=1.0)               # (B, 1)
        pooled = embed_masked.sum(dim=1) / n_active               # (B, H)
        return self.proj(pooled)                                   # (B, output)


class SingleGhostEncoder(nn.Module):
    """Checkpoint-compatible encoder for configs with at most one ghost.

    The module keeps the same `phi` and `proj` state_dict keys as
    DeepSetsGhostEncoder. With zero or one active slot it is numerically
    equivalent to DeepSets pooling, but avoids treating the 14-slot tail as a
    true multi-opponent set in the model definition.
    """

    def __init__(self, slot_dim=9, n_slots=14, phi_hidden=256,
                 phi_layers=2, output_dim=1024, weight_init='orthogonal'):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.n_slots = int(n_slots)
        self.exists_idx = 8

        self.phi = _build_mlp(self.slot_dim, int(phi_hidden), int(phi_layers),
                              dropout=0.0)
        self.proj = nn.Linear(int(phi_hidden), int(output_dim))
        _init_weights(self.phi, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.proj.weight, gain=math.sqrt(2))
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(self.proj.weight, gain=math.sqrt(2))
        nn.init.zeros_(self.proj.bias)

    def forward(self, ghost_obs):
        B = ghost_obs.shape[0]
        slots = ghost_obs.view(B, self.n_slots, self.slot_dim)
        exists = slots[..., self.exists_idx:self.exists_idx + 1]
        n_active = exists.sum(dim=1)
        slot = (slots * exists).sum(dim=1) / n_active.clamp(min=1.0)
        slot_embed = self.phi(slot)
        empty_embed = torch.zeros_like(slot_embed)
        pooled = torch.where(n_active > 0.0, slot_embed, empty_embed)
        return self.proj(pooled)


class DeepSetsActor(nn.Module):
    """Permutation-invariant actor for 1vN multi-ghost.

    Splits the input into ego (left part) and ghost slots (right part).
    Ego goes through a feed-forward projection; ghost slots go through a
    DeepSets encoder (shared phi + mask-aware mean pool). The two
    embeddings are concatenated and fed to a standard MLP trunk + Gaussian
    heads — same head shape as the plain Actor so resume of trunk+heads
    is straightforward.
    """

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_layers=4,
                 weight_init='orthogonal', dropout=0.0,
                 n_slots=14, slot_dim=9):
        super().__init__()
        assert ego_dim + ghost_dim == obs_dim, (
            f'DeepSetsActor: ego({ego_dim}) + ghost({ghost_dim}) != obs({obs_dim})')
        self.obs_dim = int(obs_dim)
        self.ego_dim = int(ego_dim)
        self.ghost_dim = int(ghost_dim)

        self.ego_proj = nn.Sequential(
            nn.Linear(self.ego_dim, int(ego_proj_dim)), nn.ReLU())
        self.ghost_encoder = DeepSetsGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)
        self.opp_relu = nn.ReLU()

        trunk_in = int(ego_proj_dim) + int(ghost_proj_dim)
        self.trunk = _build_mlp(trunk_in, hidden_dim, num_layers, dropout=dropout)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        _init_weights(self.ego_proj, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def forward(self, obs, deterministic=False):
        ego = obs[..., :self.ego_dim]
        ghost = obs[..., self.ego_dim:self.ego_dim + self.ghost_dim]
        ego_h = self.ego_proj(ego)
        ghost_h = self.opp_relu(self.ghost_encoder(ghost))
        h = torch.cat([ego_h, ghost_h], dim=-1)
        h = self.trunk(h)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class SingleGhostActor(DeepSetsActor):
    """DeepSetsActor shape with a single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_layers=4,
                 weight_init='orthogonal', dropout=0.0,
                 n_slots=14, slot_dim=9):
        super().__init__(
            obs_dim=obs_dim, action_dim=action_dim,
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            hidden_dim=hidden_dim, num_layers=num_layers,
            weight_init=weight_init, dropout=dropout,
            n_slots=n_slots, slot_dim=slot_dim,
        )
        self.ghost_encoder = SingleGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)


class TemporalDeepSetsActor(nn.Module):
    """DeepSets actor with a GRU context over deploy-safe actor observations.

    The current observation still flows directly to the action head, while the
    GRU provides a compact history feature. This keeps instantaneous geometry
    available and makes the recurrent path an additive temporal context instead
    of forcing the whole policy through memory.
    """

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_layers=4,
                 weight_init='orthogonal', dropout=0.0,
                 n_slots=14, slot_dim=9):
        super().__init__()
        assert ego_dim + ghost_dim == obs_dim, (
            f'TemporalDeepSetsActor: ego({ego_dim}) + ghost({ghost_dim}) != obs({obs_dim})')
        self.obs_dim = int(obs_dim)
        self.ego_dim = int(ego_dim)
        self.ghost_dim = int(ghost_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)

        self.ego_proj = nn.Sequential(
            nn.Linear(self.ego_dim, int(ego_proj_dim)), nn.ReLU())
        self.ghost_encoder = DeepSetsGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)
        self.opp_relu = nn.ReLU()

        self.feature_dim = int(ego_proj_dim) + int(ghost_proj_dim)
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.trunk = _build_mlp(
            self.feature_dim + self.gru_hidden_dim,
            hidden_dim, num_layers, dropout=dropout)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        _init_weights(self.ego_proj, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == 'xavier':
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def _encode_current(self, obs):
        ego = obs[..., :self.ego_dim]
        ghost = obs[..., self.ego_dim:self.ego_dim + self.ghost_dim]
        leading_shape = ego.shape[:-1]
        ego_flat = ego.reshape(-1, self.ego_dim)
        ghost_flat = ghost.reshape(-1, self.ghost_dim)
        ego_h = self.ego_proj(ego_flat)
        ghost_h = self.opp_relu(self.ghost_encoder(ghost_flat))
        h = torch.cat([ego_h, ghost_h], dim=-1)
        return h.reshape(*leading_shape, self.feature_dim)

    def forward(self, obs, hidden=None, deterministic=False):
        squeeze_time = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_time = True

        bsz, steps = obs.shape[:2]
        cur_h = self._encode_current(obs)
        gru_h, hidden_out = self.gru(cur_h, hidden)
        head_in = torch.cat([cur_h, gru_h], dim=-1)
        features = self.trunk(head_in.reshape(bsz * steps, -1))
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

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]

        return action, log_prob, mean, hidden_out


class TemporalSingleGhostActor(TemporalDeepSetsActor):
    """TemporalDeepSetsActor shape with a single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_layers=4,
                 weight_init='orthogonal', dropout=0.0,
                 n_slots=14, slot_dim=9):
        super().__init__(
            obs_dim=obs_dim, action_dim=action_dim,
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            gru_hidden_dim=gru_hidden_dim,
            hidden_dim=hidden_dim, num_layers=num_layers,
            weight_init=weight_init, dropout=dropout,
            n_slots=n_slots, slot_dim=slot_dim,
        )
        self.ghost_encoder = SingleGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)


class DeepSetsQuantileCritic(nn.Module):
    """Single QR critic with DeepSets ghost encoder.

    Action is concatenated with the (ego_h, ghost_h) features at the trunk
    input — same convention as the plain QuantileCritic but the obs side is
    now permutation-invariant over slots.
    """

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        assert ego_dim + ghost_dim == obs_dim
        self.num_quantiles = num_quantiles
        self.ego_dim = int(ego_dim)
        self.ghost_dim = int(ghost_dim)

        self.ego_proj = nn.Sequential(
            nn.Linear(self.ego_dim, int(ego_proj_dim)), nn.ReLU())
        self.ghost_encoder = DeepSetsGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)
        self.opp_relu = nn.ReLU()

        trunk_in = int(ego_proj_dim) + int(ghost_proj_dim) + int(action_dim)
        self.trunk = _build_mlp(trunk_in, hidden_dim, num_layers,
                                out_dim=num_quantiles,
                                use_layernorm=use_layernorm)
        _init_weights(self.ego_proj, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=0.01)

    def forward(self, obs, action):
        ego = obs[..., :self.ego_dim]
        ghost = obs[..., self.ego_dim:self.ego_dim + self.ghost_dim]
        ego_h = self.ego_proj(ego)
        ghost_h = self.opp_relu(self.ghost_encoder(ghost))
        x = torch.cat([ego_h, ghost_h, action], dim=-1)
        return self.trunk(x)


class SingleGhostQuantileCritic(DeepSetsQuantileCritic):
    """DeepSets critic shape with a single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__(
            obs_dim=obs_dim, action_dim=action_dim,
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm,
            n_slots=n_slots, slot_dim=slot_dim,
        )
        self.ghost_encoder = SingleGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)


class TwinDeepSetsQuantileCritic(nn.Module):
    """Twin QR critics, both DeepSets-based."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        kwargs = dict(
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm, n_slots=n_slots, slot_dim=slot_dim,
        )
        self.q1 = DeepSetsQuantileCritic(obs_dim, action_dim, **kwargs)
        self.q2 = DeepSetsQuantileCritic(obs_dim, action_dim, **kwargs)
        self.num_quantiles = num_quantiles

        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)

    def q_mean(self, obs, action):
        q1, q2 = self.forward(obs, action)
        return torch.min(q1.mean(dim=-1), q2.mean(dim=-1))


class TwinSingleGhostQuantileCritic(nn.Module):
    """Twin QR critics using the single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        kwargs = dict(
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm, n_slots=n_slots, slot_dim=slot_dim,
        )
        self.q1 = SingleGhostQuantileCritic(obs_dim, action_dim, **kwargs)
        self.q2 = SingleGhostQuantileCritic(obs_dim, action_dim, **kwargs)
        self.num_quantiles = num_quantiles

        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)

    def q_mean(self, obs, action):
        q1, q2 = self.forward(obs, action)
        return torch.min(q1.mean(dim=-1), q2.mean(dim=-1))


class TemporalDeepSetsQuantileCritic(nn.Module):
    """DeepSets QR critic with recurrent context over full critic obs.

    The recurrent state is built from observation features only. The candidate
    action is concatenated after the GRU context, so Q(s_t, a_t) can evaluate
    arbitrary actions without fabricating action history for n-step targets.
    """

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        assert ego_dim + ghost_dim == obs_dim
        self.num_quantiles = num_quantiles
        self.ego_dim = int(ego_dim)
        self.ghost_dim = int(ghost_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)

        self.ego_proj = nn.Sequential(
            nn.Linear(self.ego_dim, int(ego_proj_dim)), nn.ReLU())
        self.ghost_encoder = DeepSetsGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)
        self.opp_relu = nn.ReLU()

        self.feature_dim = int(ego_proj_dim) + int(ghost_proj_dim)
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        trunk_in = self.feature_dim + self.gru_hidden_dim + int(action_dim)
        self.trunk = _build_mlp(
            trunk_in, hidden_dim, num_layers,
            out_dim=num_quantiles, use_layernorm=use_layernorm)

        _init_weights(self.ego_proj, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.trunk, weight_init, output_gain=0.01)
        if weight_init == 'orthogonal':
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        elif weight_init == 'xavier':
            for name, param in self.gru.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def _encode_current(self, obs):
        ego = obs[..., :self.ego_dim]
        ghost = obs[..., self.ego_dim:self.ego_dim + self.ghost_dim]
        leading_shape = ego.shape[:-1]
        ego_flat = ego.reshape(-1, self.ego_dim)
        ghost_flat = ghost.reshape(-1, self.ghost_dim)
        ego_h = self.ego_proj(ego_flat)
        ghost_h = self.opp_relu(self.ghost_encoder(ghost_flat))
        h = torch.cat([ego_h, ghost_h], dim=-1)
        return h.reshape(*leading_shape, self.feature_dim)

    def forward(self, obs, action, hidden=None, return_hidden=False):
        squeeze_time = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            action = action.unsqueeze(1)
            squeeze_time = True

        bsz, steps = obs.shape[:2]
        cur_h = self._encode_current(obs)
        gru_h, hidden_out = self.gru(cur_h, hidden)
        head_in = torch.cat([cur_h, gru_h, action], dim=-1)
        quantiles = self.trunk(head_in.reshape(bsz * steps, -1))
        quantiles = quantiles.reshape(bsz, steps, self.num_quantiles)

        if squeeze_time:
            quantiles = quantiles[:, 0]
        if return_hidden:
            return quantiles, hidden_out
        return quantiles


class TemporalSingleGhostQuantileCritic(TemporalDeepSetsQuantileCritic):
    """Temporal DeepSets critic shape with a single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__(
            obs_dim=obs_dim, action_dim=action_dim,
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            gru_hidden_dim=gru_hidden_dim,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm,
            n_slots=n_slots, slot_dim=slot_dim,
        )
        self.ghost_encoder = SingleGhostEncoder(
            slot_dim=slot_dim, n_slots=n_slots,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            output_dim=int(ghost_proj_dim), weight_init=weight_init)


class TwinTemporalDeepSetsQuantileCritic(nn.Module):
    """Twin recurrent QR critics with DeepSets observation encoders."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        kwargs = dict(
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            gru_hidden_dim=gru_hidden_dim,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm, n_slots=n_slots, slot_dim=slot_dim,
        )
        self.q1 = TemporalDeepSetsQuantileCritic(
            obs_dim, action_dim, **kwargs)
        self.q2 = TemporalDeepSetsQuantileCritic(
            obs_dim, action_dim, **kwargs)
        self.num_quantiles = num_quantiles

        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, obs, action, hidden=None, return_hidden=False):
        h1 = h2 = None
        if hidden is not None:
            h1, h2 = hidden
        if return_hidden:
            q1, h1_out = self.q1(
                obs, action, hidden=h1, return_hidden=True)
            q2, h2_out = self.q2(
                obs, action, hidden=h2, return_hidden=True)
            return q1, q2, (h1_out, h2_out)
        return self.q1(obs, action, hidden=h1), self.q2(
            obs, action, hidden=h2)

    def q_mean(self, obs, action):
        q1, q2 = self.forward(obs, action)
        return torch.min(q1.mean(dim=-1), q2.mean(dim=-1))


class TwinTemporalSingleGhostQuantileCritic(nn.Module):
    """Twin recurrent QR critics using the single-active-ghost encoder."""

    def __init__(self, obs_dim, action_dim, ego_dim, ghost_dim,
                 ego_proj_dim=1024, ghost_proj_dim=1024,
                 phi_hidden=256, phi_layers=2, gru_hidden_dim=256,
                 hidden_dim=2048, num_quantiles=32, num_layers=4,
                 weight_init='orthogonal', use_layernorm=False,
                 n_slots=14, slot_dim=9):
        super().__init__()
        kwargs = dict(
            ego_dim=ego_dim, ghost_dim=ghost_dim,
            ego_proj_dim=ego_proj_dim, ghost_proj_dim=ghost_proj_dim,
            phi_hidden=phi_hidden, phi_layers=phi_layers,
            gru_hidden_dim=gru_hidden_dim,
            hidden_dim=hidden_dim, num_quantiles=num_quantiles,
            num_layers=num_layers, weight_init=weight_init,
            use_layernorm=use_layernorm, n_slots=n_slots, slot_dim=slot_dim,
        )
        self.q1 = TemporalSingleGhostQuantileCritic(
            obs_dim, action_dim, **kwargs)
        self.q2 = TemporalSingleGhostQuantileCritic(
            obs_dim, action_dim, **kwargs)
        self.num_quantiles = num_quantiles

        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, obs, action, hidden=None, return_hidden=False):
        h1 = h2 = None
        if hidden is not None:
            h1, h2 = hidden
        if return_hidden:
            q1, h1_out = self.q1(
                obs, action, hidden=h1, return_hidden=True)
            q2, h2_out = self.q2(
                obs, action, hidden=h2, return_hidden=True)
            return q1, q2, (h1_out, h2_out)
        return self.q1(obs, action, hidden=h1), self.q2(
            obs, action, hidden=h2)

    def q_mean(self, obs, action):
        q1, q2 = self.forward(obs, action)
        return torch.min(q1.mean(dim=-1), q2.mean(dim=-1))


class Actor(nn.Module):
    """Squashed Gaussian policy.

    Input: obs (B, obs_dim)
    Output: action (B, action_dim) in [-1, 1] via tanh squashing

    v31: Variable depth (default 4 layers × 2048 units).
    """

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_layers=4, weight_init='orthogonal', dropout=0.0):
        super().__init__()
        self.trunk = _build_mlp(obs_dim, hidden_dim, num_layers, dropout=dropout)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Weight initialization
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        # Output heads: small init
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def forward(self, obs, deterministic=False):
        """Sample action and compute log probability.

        Returns:
            action: (B, action_dim) squashed to [-1, 1]
            log_prob: (B, 1) log probability of the action
            mean: (B, action_dim) mean of the Gaussian (for deterministic eval)
        """
        h = self.trunk(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        dist = Normal(mean, std)

        if deterministic:
            action_pre = mean
        else:
            action_pre = dist.rsample()  # reparameterization trick

        # Tanh squashing
        action = torch.tanh(action_pre)

        # Log prob with tanh correction
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob, mean


class GhostResidualActor(nn.Module):
    """Frozen state-solo actor + small ghost-only residual.

    Architecture:
        obs[:base_obs_dim]            → solo_actor (frozen) → base_action
        obs[:] + base_action          → residual_trunk → (mean/std/gate)
        residual = gate * scale * tanh(rsample)
        action = clamp(base_action + residual, -1, 1)

    The solo actor preserves the lap-running policy. The residual sees the
    full obs (ego state + ghost 5-dim) and the base action context, then
    learns a small gated correction in action space — primarily for ghost
    avoidance. With gate-init bias = -6, residual ≈ 0 at the start of
    training so the policy starts equivalent to the solo behaviour.
    """

    def __init__(
        self,
        full_obs_dim: int,             # 587 = base_obs_dim + ghost_obs_dim
        base_obs_dim: int,             # 582
        action_dim: int,
        solo_hidden_dim: int = 2048,
        solo_num_layers: int = 4,
        solo_actor_dropout: float = 0.0,
        residual_hidden_dim: int = 512,
        residual_num_layers: int = 2,
        steer_residual_scale: float = 0.2,
        accel_residual_scale: float = 0.3,
        gate_init_bias: float = -6.0,
        use_exists_gate: bool = False,   # use ghost_exists obs as gate (binary)
        weight_init: str = 'orthogonal',
    ):
        super().__init__()
        self.full_obs_dim = int(full_obs_dim)
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        assert self.full_obs_dim > self.base_obs_dim, (
            f'full_obs_dim ({self.full_obs_dim}) must exceed '
            f'base_obs_dim ({self.base_obs_dim})')

        # Frozen solo actor over base obs (582 ego state).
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

        # Residual branch: (full_obs + base_action) → small MLP → action delta
        residual_in_dim = self.full_obs_dim + self.action_dim
        self.residual_trunk = _build_mlp(
            residual_in_dim,
            int(residual_hidden_dim),
            int(residual_num_layers),
            dropout=0.0,
        )
        self.residual_mean_head = nn.Linear(int(residual_hidden_dim), self.action_dim)
        self.residual_log_std_head = nn.Linear(int(residual_hidden_dim), self.action_dim)
        self.gate_head = nn.Linear(int(residual_hidden_dim), self.action_dim)

        residual_scale = torch.full((self.action_dim,), float(accel_residual_scale))
        if self.action_dim >= 1:
            residual_scale[0] = float(steer_residual_scale)
        self.register_buffer('residual_scale', residual_scale)
        self.gate_init_bias = float(gate_init_bias)
        self.use_exists_gate = bool(use_exists_gate)
        self._init_trainable(weight_init)

    def _init_trainable(self, weight_init: str) -> None:
        _init_weights(self.residual_trunk, weight_init, output_gain=math.sqrt(2))
        # Mean-head: small but non-zero so gate gradient ∂action/∂gate ≠ 0
        # at step 0 (otherwise the chicken-and-egg loop keeps the gate dead).
        nn.init.orthogonal_(self.residual_mean_head.weight, gain=0.05)
        nn.init.zeros_(self.residual_mean_head.bias)
        nn.init.zeros_(self.residual_log_std_head.weight)
        nn.init.constant_(self.residual_log_std_head.bias, -2.0)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, self.gate_init_bias)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep solo policy in eval mode regardless (no Dropout/BN drift).
        self.solo_actor.eval()
        return self

    def load_solo_checkpoint(self, path: str, strict: bool = True) -> dict:
        """Load the solo actor weights from a state-based checkpoint."""
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        actor_state = ckpt.get('actor', ckpt)
        # Strip ghost-padded columns if checkpoint is 587-dim — keep only 582.
        first_layer = 'trunk.0.weight'
        if first_layer in actor_state:
            w = actor_state[first_layer]
            if w.dim() == 2 and w.shape[1] > self.base_obs_dim:
                actor_state = dict(actor_state)
                actor_state[first_layer] = w[:, :self.base_obs_dim].contiguous()
        missing, unexpected = self.solo_actor.load_state_dict(actor_state, strict=strict)
        self.solo_actor.requires_grad_(False)
        self.solo_actor.eval()
        return {
            'missing_keys': list(missing),
            'unexpected_keys': list(unexpected),
            'checkpoint_config': ckpt.get('config_snapshot', {}),
        }

    def forward(self, obs, deterministic=False):
        """obs: (B, full_obs_dim).
        Returns (action, log_prob, mean) — same contract as Actor.
        """
        base_obs = obs[..., :self.base_obs_dim]

        # Frozen base action (deterministic from solo)
        with torch.no_grad():
            self.solo_actor.eval()
            base_action, _, _ = self.solo_actor(base_obs, deterministic=True)
        base_action_ctx = base_action.detach()

        # Residual
        residual_input = torch.cat([obs, base_action_ctx], dim=-1)
        h = self.residual_trunk(residual_input)
        residual_mean = self.residual_mean_head(h)
        residual_log_std = self.residual_log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        residual_std = residual_log_std.exp()

        dist = Normal(residual_mean, residual_std)
        residual_pre = residual_mean if deterministic else dist.rsample()
        residual_action = torch.tanh(residual_pre)
        residual_log_prob = dist.log_prob(residual_pre)
        residual_log_prob -= torch.log(1.0 - residual_action.pow(2) + 1e-6)
        residual_log_prob = residual_log_prob.sum(dim=-1, keepdim=True)

        gate = torch.sigmoid(self.gate_head(h))
        scaled = self.residual_scale.view(1, -1) * residual_action
        # When use_exists_gate=True replace the learnable gate with the raw
        # ghost_exists bit from obs (binary 0/1). Bypasses the gate-stuck
        # bottleneck — residual flows freely whenever a ghost is active.
        if self.use_exists_gate:
            gate_value = obs[..., -1:]
            gate = gate_value.expand(-1, self.action_dim)
        correction = gate * scaled
        action = torch.clamp(base_action_ctx + correction, -1.0, 1.0)

        # Compose mean (base + residual_mean projected) for deterministic eval
        if deterministic:
            mean_correction = (gate * self.residual_scale.view(1, -1)
                               * torch.tanh(residual_mean))
            mean = torch.clamp(base_action_ctx + mean_correction, -1.0, 1.0)
        else:
            mean = action

        return action, residual_log_prob, mean



class GRUActor(nn.Module):
    """Actor with GRU temporal memory for smooth steering control.

    Input: obs (B, obs_dim) or (B, T, obs_dim)
    Output: action, log_prob, mean, hidden_out
    """

    def __init__(self, obs_dim, action_dim, gru_hidden_dim=256,
                 hidden_dim=2048, num_layers=4, weight_init='orthogonal',
                 dropout=0.0, obs_projection_dim=0):
        super().__init__()
        self.obs_dim = obs_dim
        self.gru_hidden_dim = gru_hidden_dim

        # Optional projection to reduce GRU input size
        if obs_projection_dim > 0:
            self.obs_proj = nn.Sequential(
                nn.Linear(obs_dim, obs_projection_dim),
                nn.ReLU(),
            )
            gru_input_dim = obs_projection_dim
        else:
            self.obs_proj = None
            gru_input_dim = obs_dim

        self.gru = nn.GRU(
            input_size=gru_input_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.trunk = _build_mlp(gru_hidden_dim, hidden_dim, num_layers,
                                dropout=dropout)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Weight initialization
        _init_weights(self.trunk, weight_init, output_gain=math.sqrt(2))
        if self.obs_proj is not None:
            _init_weights(self.obs_proj, weight_init, output_gain=math.sqrt(2))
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

    def forward(self, obs, hidden=None, deterministic=False):
        """Forward pass supporting single-step and sequence input.

        Args:
            obs: (B, obs_dim) single step or (B, T, obs_dim) sequence
            hidden: (1, B, gru_hidden_dim) or None
            deterministic: if True, use mean action

        Returns:
            action, log_prob, mean, hidden_out
        """
        squeeze_time = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)  # (B, 1, obs_dim)
            squeeze_time = True

        bsz, steps = obs.shape[:2]

        # Optional projection
        if self.obs_proj is not None:
            gru_in = self.obs_proj(obs.reshape(bsz * steps, -1))
            gru_in = gru_in.reshape(bsz, steps, -1)
        else:
            gru_in = obs

        # GRU
        gru_out, hidden_out = self.gru(gru_in, hidden)

        # MLP trunk + action heads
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

        # Reshape back to (B, T, ...)
        action = action.reshape(bsz, steps, -1)
        log_prob = log_prob.reshape(bsz, steps, -1)
        mean = mean.reshape(bsz, steps, -1)

        if squeeze_time:
            action = action[:, 0]
            log_prob = log_prob[:, 0]
            mean = mean[:, 0]

        return action, log_prob, mean, hidden_out


class SocialActor(nn.Module):
    """Actor with separate base/social encoders and late fusion."""

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_layers=4, weight_init='orthogonal', dropout=0.0,
                 base_obs_dim=573, social_obs_dim=36,
                 social_hidden_dim=256, social_num_layers=2):
        super().__init__()
        if base_obs_dim + social_obs_dim != obs_dim:
            raise ValueError(
                f'SocialActor obs split mismatch: {base_obs_dim}+{social_obs_dim}!={obs_dim}')
        self.base_obs_dim = int(base_obs_dim)
        self.social_obs_dim = int(social_obs_dim)
        self.base_trunk = _build_mlp(
            self.base_obs_dim, hidden_dim, num_layers, dropout=dropout)
        self.social_trunk = _build_mlp(
            self.social_obs_dim, social_hidden_dim, social_num_layers)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + social_hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        _init_weights(self.base_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.social_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.fusion, weight_init, output_gain=math.sqrt(2))
        if weight_init == 'orthogonal':
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.xavier_uniform_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

    def _encode(self, obs):
        base = obs[..., :self.base_obs_dim]
        social = obs[..., self.base_obs_dim:self.base_obs_dim + self.social_obs_dim]
        base_h = self.base_trunk(base)
        social_h = self.social_trunk(social)
        return self.fusion(torch.cat([base_h, social_h], dim=-1))

    def forward(self, obs, deterministic=False):
        h = self._encode(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        dist = Normal(mean, std)
        action_pre = mean if deterministic else dist.rsample()
        action = torch.tanh(action_pre)
        log_prob = dist.log_prob(action_pre)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class QuantileCritic(nn.Module):
    """Single Quantile-Regression Q-network.

    Input: (obs, action) → N quantiles of Q-value distribution
    Output: (B, num_quantiles)

    v31: Variable depth (default 4 layers × 2048 units).
    """

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_quantiles=32, num_layers=4, weight_init='orthogonal',
                 use_layernorm=False):
        super().__init__()
        self.num_quantiles = num_quantiles
        self.net = _build_mlp(obs_dim + action_dim, hidden_dim, num_layers,
                              out_dim=num_quantiles, use_layernorm=use_layernorm)
        _init_weights(self.net, weight_init, output_gain=0.01)

    def forward(self, obs, action):
        """
        Returns:
            quantiles: (B, num_quantiles)
        """
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class TwinQuantileCritic(nn.Module):
    """Twin Quantile-Regression critics for QR-SAC.

    Two independent QR critics to reduce overestimation bias.
    """

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_quantiles=32, num_layers=4, weight_init='orthogonal',
                 use_layernorm=False):
        super().__init__()
        self.q1 = QuantileCritic(obs_dim, action_dim, hidden_dim,
                                 num_quantiles, num_layers, weight_init,
                                 use_layernorm=use_layernorm)
        self.q2 = QuantileCritic(obs_dim, action_dim, hidden_dim,
                                 num_quantiles, num_layers, weight_init,
                                 use_layernorm=use_layernorm)
        self.num_quantiles = num_quantiles

        # Fixed quantile midpoints: tau_i = (2i + 1) / (2N) for i = 0..N-1
        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles  # midpoints
        self.register_buffer('taus', taus)  # (N,)

    def forward(self, obs, action):
        """
        Returns:
            q1_quantiles: (B, N)
            q2_quantiles: (B, N)
        """
        return self.q1(obs, action), self.q2(obs, action)

    def q_mean(self, obs, action):
        """Mean Q-value (average over quantiles) from minimum of two critics."""
        q1, q2 = self.forward(obs, action)
        q_min = torch.min(q1.mean(dim=-1), q2.mean(dim=-1))
        return q_min


class SocialQuantileCritic(nn.Module):
    """Single QR critic with separate base/social encoders and late fusion."""

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_quantiles=32, num_layers=4, weight_init='orthogonal',
                 use_layernorm=False, base_obs_dim=573, social_obs_dim=36,
                 social_hidden_dim=256, social_num_layers=2):
        super().__init__()
        if base_obs_dim + social_obs_dim != obs_dim:
            raise ValueError(
                f'SocialQuantileCritic obs split mismatch: {base_obs_dim}+{social_obs_dim}!={obs_dim}')
        self.base_obs_dim = int(base_obs_dim)
        self.social_obs_dim = int(social_obs_dim)
        self.base_trunk = _build_mlp(
            self.base_obs_dim + action_dim, hidden_dim, num_layers,
            dropout=0.0, use_layernorm=use_layernorm)
        self.social_trunk = _build_mlp(
            self.social_obs_dim, social_hidden_dim, social_num_layers)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + social_hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_quantiles),
        )
        _init_weights(self.base_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.social_trunk, weight_init, output_gain=math.sqrt(2))
        _init_weights(self.fusion, weight_init, output_gain=0.01)

    def forward(self, obs, action):
        base = obs[..., :self.base_obs_dim]
        social = obs[..., self.base_obs_dim:self.base_obs_dim + self.social_obs_dim]
        base_h = self.base_trunk(torch.cat([base, action], dim=-1))
        social_h = self.social_trunk(social)
        return self.fusion(torch.cat([base_h, social_h], dim=-1))


class SocialTwinQuantileCritic(nn.Module):
    """Twin QR critics with split base/social encoders."""

    def __init__(self, obs_dim, action_dim, hidden_dim=2048,
                 num_quantiles=32, num_layers=4, weight_init='orthogonal',
                 use_layernorm=False, base_obs_dim=573, social_obs_dim=36,
                 social_hidden_dim=256, social_num_layers=2):
        super().__init__()
        self.q1 = SocialQuantileCritic(
            obs_dim, action_dim, hidden_dim, num_quantiles, num_layers,
            weight_init, use_layernorm,
            base_obs_dim=base_obs_dim, social_obs_dim=social_obs_dim,
            social_hidden_dim=social_hidden_dim, social_num_layers=social_num_layers)
        self.q2 = SocialQuantileCritic(
            obs_dim, action_dim, hidden_dim, num_quantiles, num_layers,
            weight_init, use_layernorm,
            base_obs_dim=base_obs_dim, social_obs_dim=social_obs_dim,
            social_hidden_dim=social_hidden_dim, social_num_layers=social_num_layers)
        self.num_quantiles = num_quantiles

        taus = torch.arange(num_quantiles, dtype=torch.float32) / num_quantiles
        taus = taus + 0.5 / num_quantiles
        self.register_buffer('taus', taus)

    def forward(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)

    def q_mean(self, obs, action):
        q1, q2 = self.forward(obs, action)
        q_min = torch.min(q1.mean(dim=-1), q2.mean(dim=-1))
        return q_min


def quantile_huber_loss(quantiles, target, taus, kappa=1.0):
    """Quantile Huber loss for QR-DQN/QR-SAC.

    Args:
        quantiles: (B, N) predicted quantiles
        target: (B, N) target quantiles
        taus: (N,) quantile midpoints
        kappa: Huber loss threshold

    Returns:
        scalar loss
    """
    # TD error: (B, N_pred, N_target)
    td_error = target.unsqueeze(1) - quantiles.unsqueeze(2)

    # Huber loss element
    huber = torch.where(
        td_error.abs() <= kappa,
        0.5 * td_error.pow(2),
        kappa * (td_error.abs() - 0.5 * kappa)
    )

    # Asymmetric weight: |tau - I(td_error < 0)|
    weight = torch.abs(taus.unsqueeze(0).unsqueeze(2) - (td_error < 0).float())

    loss = (weight * huber).mean()
    return loss


class QRSACAgent:
    """QR-SAC agent combining actor, twin QR critic, and entropy coefficient.

    v31: GT Sophy-faithful — 4×2048 networks, fixed alpha=0.01, orthogonal init.
    Actor outputs raw [steer, accel] ∈ [-1,1]² directly.
    """

    TARGET_CLAMP_MAX = 500.0  # Q-value upper clamp for target quantiles

    def __init__(self, obs_dim, action_dim, config, device='cuda'):
        self.device = device
        self.config = config
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_quantiles = config.num_quantiles

        num_layers = getattr(config, 'num_hidden_layers', 4)
        weight_init = getattr(config, 'weight_init', 'orthogonal')
        critic_layernorm = getattr(config, 'critic_layernorm', False)
        actor_dropout = getattr(config, 'actor_dropout', 0.0)

        self.use_gru = getattr(config, 'use_gru', False)
        self._actor_is_recurrent = False
        self._critic_is_recurrent = False
        self.ghost_residual = bool(getattr(config, 'ghost_residual_enabled', False))
        self.actor_arch = str(getattr(config, 'actor_arch', 'mlp')).lower()
        actor_only = bool(getattr(config, 'actor_only', False))

        # Multi-ghost 1vN: monolithic plain MLP actor with asym slicing.
        # Critic sees full ego + ghost; actor strips per-tire slip from ego.
        from morai_rl.features import (
            MULTIGHOST_FULL_OBS_DIM, MULTIGHOST_OBS_DIM,
            MULTIGHOST_ACTOR_OBS_DIM, MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
            MULTIGHOST_ACTOR_OBS_DIM_LOOKAHEAD5, NON_TIRE_OBS_INDICES,
            NON_TIRE_OBS_INDICES_LOOKAHEAD5,
            ACTOR_OBS_DIM_NO_TIRE, OBS_DIM as _EGO_OBS_DIM,
            ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5,
            OBS_DIM_LOOKAHEAD5 as _EGO_OBS_DIM_LOOKAHEAD5,
            SINGLE_GHOST_ACTOR_OBS_DIM,
            SINGLE_GHOST_ACTOR_OBS_DIM_LOOKAHEAD5,
            SINGLE_GHOST_FULL_OBS_DIM,
            SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
            SINGLE_GHOST_SLOT_OBS_DIM,
        )
        if obs_dim in (
                MULTIGHOST_FULL_OBS_DIM,
                MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
                SINGLE_GHOST_FULL_OBS_DIM,
                SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5):
            lookahead5 = obs_dim in (
                MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
                SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
            )
            single_slot_obs = obs_dim in (
                SINGLE_GHOST_FULL_OBS_DIM,
                SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
            )
            ego_obs_dim = (
                _EGO_OBS_DIM_LOOKAHEAD5 if lookahead5 else _EGO_OBS_DIM)
            actor_ego_dim = (
                ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5
                if lookahead5 else ACTOR_OBS_DIM_NO_TIRE)
            if single_slot_obs:
                actor_obs_dim = (
                    SINGLE_GHOST_ACTOR_OBS_DIM_LOOKAHEAD5
                    if lookahead5 else SINGLE_GHOST_ACTOR_OBS_DIM)
                ghost_obs_dim = SINGLE_GHOST_SLOT_OBS_DIM
                ghost_n_slots = 1
            else:
                actor_obs_dim = (
                    MULTIGHOST_ACTOR_OBS_DIM_LOOKAHEAD5
                    if lookahead5 else MULTIGHOST_ACTOR_OBS_DIM)
                ghost_obs_dim = MULTIGHOST_OBS_DIM
                ghost_n_slots = 14
            non_tire_indices = (
                NON_TIRE_OBS_INDICES_LOOKAHEAD5
                if lookahead5 else NON_TIRE_OBS_INDICES)

            # Asym keep_idx: NON_TIRE ego + ghost tail unchanged.
            keep_idx = list(non_tire_indices) + list(range(ego_obs_dim, obs_dim))
            self._actor_keep_idx = torch.as_tensor(
                keep_idx, dtype=torch.long, device=device)

            actor_arch = self.actor_arch
            set_actor_arches = (
                'deepsets', 'temporal_deepsets',
                'single_ghost', 'temporal_single_ghost',
            )
            temporal_set_actor_arches = (
                'temporal_deepsets', 'temporal_single_ghost',
            )
            single_ghost_actor_arches = (
                'single_ghost', 'temporal_single_ghost',
            )
            if actor_arch in set_actor_arches:
                # Set-style actor family over the fixed 14-slot ghost tail.
                # `single_ghost` variants keep checkpoint-compatible weights
                # while assuming at most one active opponent at runtime.
                ego_proj_dim = int(getattr(config, 'deepsets_ego_proj_dim', 1024))
                ghost_proj_dim = int(getattr(config, 'deepsets_ghost_proj_dim', 1024))
                phi_hidden = int(getattr(config, 'deepsets_phi_hidden', 256))
                phi_layers = int(getattr(config, 'deepsets_phi_layers', 2))
                if actor_arch in temporal_set_actor_arches:
                    self.use_gru = True
                    self._actor_is_recurrent = True
                    actor_cls = (
                        TemporalSingleGhostActor
                        if actor_arch == 'temporal_single_ghost'
                        else TemporalDeepSetsActor
                    )
                    self.actor = actor_cls(
                        obs_dim=actor_obs_dim,
                        action_dim=action_dim,
                        ego_dim=actor_ego_dim,
                        ghost_dim=ghost_obs_dim,
                        ego_proj_dim=ego_proj_dim,
                        ghost_proj_dim=ghost_proj_dim,
                        phi_hidden=phi_hidden,
                        phi_layers=phi_layers,
                        gru_hidden_dim=int(getattr(config, 'gru_hidden_dim', 256)),
                        hidden_dim=config.hidden_dim,
                        num_layers=num_layers,
                        weight_init=weight_init,
                        dropout=actor_dropout,
                        n_slots=ghost_n_slots,
                    ).to(device)
                else:
                    self.use_gru = False
                    actor_cls = (
                        SingleGhostActor
                        if actor_arch == 'single_ghost'
                        else DeepSetsActor
                    )
                    self.actor = actor_cls(
                        obs_dim=actor_obs_dim,
                        action_dim=action_dim,
                        ego_dim=actor_ego_dim,
                        ghost_dim=ghost_obs_dim,
                        ego_proj_dim=ego_proj_dim,
                        ghost_proj_dim=ghost_proj_dim,
                        phi_hidden=phi_hidden,
                        phi_layers=phi_layers,
                        hidden_dim=config.hidden_dim,
                        num_layers=num_layers,
                        weight_init=weight_init,
                        dropout=actor_dropout,
                        n_slots=ghost_n_slots,
                    ).to(device)
                if actor_only:
                    self.critic = None
                    self.critic_target = None
                else:
                    critic_use_gru = bool(getattr(config, 'critic_use_gru', False))
                    if critic_use_gru and actor_arch in temporal_set_actor_arches:
                        self._critic_is_recurrent = True
                        critic_gru_hidden_dim = int(getattr(
                            config, 'critic_gru_hidden_dim',
                            getattr(config, 'gru_hidden_dim', 256)))
                        critic_cls = (
                            TwinTemporalSingleGhostQuantileCritic
                            if actor_arch == 'temporal_single_ghost'
                            else TwinTemporalDeepSetsQuantileCritic
                        )
                        critic_kwargs = dict(gru_hidden_dim=critic_gru_hidden_dim)
                    else:
                        critic_cls = (
                            TwinSingleGhostQuantileCritic
                            if actor_arch in single_ghost_actor_arches
                            else TwinDeepSetsQuantileCritic
                        )
                        critic_kwargs = {}
                    common_critic_kwargs = dict(
                        obs_dim=obs_dim,
                        action_dim=action_dim,
                        ego_dim=ego_obs_dim,
                        ghost_dim=ghost_obs_dim,
                        ego_proj_dim=ego_proj_dim,
                        ghost_proj_dim=ghost_proj_dim,
                        phi_hidden=phi_hidden,
                        phi_layers=phi_layers,
                        hidden_dim=config.hidden_dim,
                        num_quantiles=config.num_quantiles,
                        num_layers=num_layers,
                        weight_init=weight_init,
                        use_layernorm=critic_layernorm,
                        n_slots=ghost_n_slots,
                        **critic_kwargs,
                    )
                    self.critic = critic_cls(**common_critic_kwargs).to(device)
                    self.critic_target = critic_cls(**common_critic_kwargs).to(device)
            else:
                self.use_gru = False
                # Default: monolithic plain MLP (slot-position dependent).
                self.actor = Actor(
                    actor_obs_dim, action_dim, config.hidden_dim,
                    num_layers, weight_init, dropout=actor_dropout,
                ).to(device)
                if actor_only:
                    self.critic = None
                    self.critic_target = None
                else:
                    self.critic = TwinQuantileCritic(
                        obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                        num_layers, weight_init, use_layernorm=critic_layernorm
                    ).to(device)
                    self.critic_target = TwinQuantileCritic(
                        obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                        num_layers, weight_init, use_layernorm=critic_layernorm
                    ).to(device)
        elif self.ghost_residual:
            base_obs_dim = int(getattr(config, 'ghost_residual_base_obs_dim', 582))
            self.actor = GhostResidualActor(
                full_obs_dim=obs_dim,
                base_obs_dim=base_obs_dim,
                action_dim=action_dim,
                solo_hidden_dim=int(getattr(config, 'hidden_dim', 2048)),
                solo_num_layers=int(num_layers),
                solo_actor_dropout=float(actor_dropout),
                residual_hidden_dim=int(getattr(config, 'ghost_residual_hidden_dim', 512)),
                residual_num_layers=int(getattr(config, 'ghost_residual_num_layers', 2)),
                steer_residual_scale=float(getattr(config, 'ghost_residual_steer_scale', 0.2)),
                accel_residual_scale=float(getattr(config, 'ghost_residual_accel_scale', 0.3)),
                gate_init_bias=float(getattr(config, 'ghost_residual_gate_init_bias', -6.0)),
                use_exists_gate=bool(getattr(config, 'ghost_residual_use_exists_gate', False)),
                weight_init=weight_init,
            ).to(device)
            if actor_only:
                self.critic = None
                self.critic_target = None
            else:
                self.critic = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
                self.critic_target = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
        elif self.use_gru:
            self._actor_is_recurrent = True
            gru_hidden_dim = getattr(config, 'gru_hidden_dim', 256)
            gru_obs_proj = getattr(config, 'gru_obs_projection_dim', 0)
            self.actor = GRUActor(
                obs_dim, action_dim, gru_hidden_dim=gru_hidden_dim,
                hidden_dim=config.hidden_dim, num_layers=num_layers,
                weight_init=weight_init, dropout=actor_dropout,
                obs_projection_dim=gru_obs_proj).to(device)
            if actor_only:
                self.critic = None
                self.critic_target = None
            else:
                # Critic stays MLP (asymmetric)
                self.critic = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
                self.critic_target = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
        elif getattr(config, 'social_branch_enabled', False):
            base_obs_dim = getattr(config, 'social_base_obs_dim', 573)
            social_obs_dim = getattr(config, 'social_obs_dim', 36)
            social_hidden_dim = getattr(config, 'social_hidden_dim', 256)
            social_num_layers = getattr(config, 'social_num_layers', 2)
            self.actor = SocialActor(
                obs_dim, action_dim, config.hidden_dim, num_layers, weight_init,
                dropout=actor_dropout, base_obs_dim=base_obs_dim,
                social_obs_dim=social_obs_dim,
                social_hidden_dim=social_hidden_dim,
                social_num_layers=social_num_layers).to(device)
            if actor_only:
                self.critic = None
                self.critic_target = None
            else:
                self.critic = SocialTwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm,
                    base_obs_dim=base_obs_dim, social_obs_dim=social_obs_dim,
                    social_hidden_dim=social_hidden_dim,
                    social_num_layers=social_num_layers).to(device)
                self.critic_target = SocialTwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm,
                    base_obs_dim=base_obs_dim, social_obs_dim=social_obs_dim,
                    social_hidden_dim=social_hidden_dim,
                    social_num_layers=social_num_layers).to(device)
        else:
            # Asymmetric actor-critic (Lee 2025 pattern):
            #   actor sees the deploy-safe slice (no per-tire slip dims at idx
            #   14..21) — total 574 dims;
            #   critic sees the full 582 ego proprio (per-tire as privileged
            #   information for stable Q-learning).
            from morai_rl.features import (
                NON_TIRE_OBS_INDICES, ACTOR_OBS_DIM_NO_TIRE, OBS_DIM,
            )
            if obs_dim == OBS_DIM:
                actor_input_dim = ACTOR_OBS_DIM_NO_TIRE   # 574
                self._actor_keep_idx = torch.as_tensor(
                    NON_TIRE_OBS_INDICES, dtype=torch.long, device=device)
            else:
                actor_input_dim = obs_dim
                self._actor_keep_idx = None
            self._critic_keep_idx = None
            self.actor = Actor(
                actor_input_dim, action_dim, config.hidden_dim,
                num_layers, weight_init, dropout=actor_dropout).to(device)
            if actor_only:
                self.critic = None
                self.critic_target = None
            else:
                self.critic = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
                self.critic_target = TwinQuantileCritic(
                    obs_dim, action_dim, config.hidden_dim, config.num_quantiles,
                    num_layers, weight_init, use_layernorm=critic_layernorm
                ).to(device)
        if not actor_only:
            self.critic_target.load_state_dict(self.critic.state_dict())
            self.critic_target.requires_grad_(False)


        if actor_only:
            fixed_val = getattr(config, 'alpha_fixed', 0.01)
            self.alpha_auto = False
            self.log_alpha = torch.tensor([math.log(fixed_val)], device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(fixed_val)
            self.alpha_optimizer = None
            self.actor_optimizer = None
            self.critic_optimizer = None
            self._update_count = 0
            self._global_step = 0
            self._reinit_done = False
            return

        # Alpha (entropy coefficient)
        self.alpha_auto = getattr(config, 'alpha_auto', False)
        if self.alpha_auto:
            _alpha_init = getattr(config, 'alpha_init', None) or 0.1
            self.log_alpha = torch.tensor(
                [math.log(_alpha_init)], requires_grad=True, device=device)
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(config.alpha_min)
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_lr
            )
        else:
            # Fixed alpha — no optimizer
            fixed_val = getattr(config, 'alpha_fixed', 0.01)
            self.log_alpha = torch.tensor(
                [math.log(fixed_val)], device=device
            )
            self.target_entropy = config.target_entropy
            self.log_alpha_min = math.log(fixed_val)
            self.alpha_optimizer = None

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )

        self._update_count = 0
        self._global_step = 0
        self._reinit_done = False

    def reinitialize(self):
        """Reinitialize network weights (primacy bias mitigation).

        Resets actor + critic weights and optimizers.
        Preserves alpha, replay buffer is external.
        """
        weight_init = getattr(self.config, 'weight_init', 'orthogonal')
        _init_weights(self.actor, weight_init)
        _init_weights(self.critic, weight_init)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_lr)
        self._update_count = 0
        print('[Agent] Network reinitialized (primacy bias reset)', flush=True)

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def _actor_obs(self, obs):
        """Slice replay obs to actor-side obs.

        With slip_estimator: obs is 590 (582 sim + 8 estimated). Actor sees
        582 with idx 14..21 swapped to the estimated tail.

        No-op when ``_actor_keep_idx`` is None (other actor branches —
        ghost_residual / GRU / social — have their own obs handling and
        bypass this slicing)."""
        idx = getattr(self, '_actor_keep_idx', None)
        if idx is None:
            return obs
        return obs.index_select(-1, idx)

    def _critic_obs(self, obs):
        """Slice replay obs to critic-side obs.

        With slip_estimator: obs is 590 (582 sim + 8 estimated). Critic
        sees first 582 dims (sim per-tire ground truth).

        No-op when ``_critic_keep_idx`` is None."""
        idx = getattr(self, '_critic_keep_idx', None)
        if idx is None:
            return obs
        return obs.index_select(-1, idx)

    @torch.no_grad()
    def select_action(self, obs, deterministic=False, hidden=None):
        """Select action for a single observation."""
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        if self.use_gru:
            action, _, _, hidden_out = self.actor(
                self._actor_obs(obs_t), hidden=hidden,
                deterministic=deterministic)
            return action.cpu().numpy().flatten(), hidden_out
        action, _, _ = self.actor(self._actor_obs(obs_t),
                                   deterministic=deterministic)
        return action.cpu().numpy().flatten()

    @torch.no_grad()
    def select_action_batch(self, obs_batch, deterministic=False, hidden=None):
        """Select actions for a batch of observations."""
        obs_t = torch.from_numpy(obs_batch)
        if str(self.device).startswith('cuda'):
            obs_t = obs_t.pin_memory().to(self.device, non_blocking=True)
        else:
            obs_t = obs_t.to(self.device)
        if self.use_gru:
            actions, _, _, hidden_out = self.actor(
                self._actor_obs(obs_t), hidden=hidden,
                deterministic=deterministic)
            return actions.cpu().numpy(), hidden_out
        actions, _, _ = self.actor(self._actor_obs(obs_t),
                                    deterministic=deterministic)
        return actions.cpu().numpy()

    def set_global_step(self, step):
        """Update global step for schedules (including alpha warmup)."""
        self._global_step = step
        # Alpha warmup: linear decay from alpha_init to alpha_fixed
        if not self.alpha_auto:
            cfg = self.config
            alpha_init = getattr(cfg, 'alpha_init', None)
            alpha_final = getattr(cfg, 'alpha_fixed', 0.01)
            alpha_warmup_steps = getattr(cfg, 'alpha_warmup_steps', 0)
            if alpha_init is not None and alpha_warmup_steps > 0:
                if step < alpha_warmup_steps:
                    t = step / alpha_warmup_steps
                    alpha = alpha_init + (alpha_final - alpha_init) * t
                else:
                    alpha = alpha_final
                self.log_alpha.data.fill_(math.log(max(alpha, 1e-8)))

    def _apply_lr_schedule(self):
        """Cosine LR decay after lr_decay_start steps."""
        cfg = self.config
        if not hasattr(cfg, 'lr_decay_start') or self._global_step < cfg.lr_decay_start:
            return
        decay_start = cfg.lr_decay_start
        decay_end = getattr(cfg, 'lr_decay_end', 10_000_000)
        lr_min = getattr(cfg, 'lr_decay_min', 5e-6)
        progress = min(1.0, (self._global_step - decay_start) / max(1, decay_end - decay_start))
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        actor_lr = lr_min + (cfg.actor_lr - lr_min) * cos_factor
        critic_lr = lr_min + (cfg.critic_lr - lr_min) * cos_factor
        for pg in self.actor_optimizer.param_groups:
            pg['lr'] = actor_lr
        for pg in self.critic_optimizer.param_groups:
            pg['lr'] = critic_lr

    def _apply_alpha_schedule(self):
        """Alpha floor stepdown (only for auto-alpha mode)."""
        if not self.alpha_auto:
            return
        cfg = self.config
        if not hasattr(cfg, 'alpha_schedule_step'):
            return
        if self._global_step >= cfg.alpha_schedule_step:
            new_min = getattr(cfg, 'alpha_min_final', 0.001)
            self.log_alpha_min = math.log(new_min)

    def _batch_tensor(self, arr):
        tensor = torch.from_numpy(np.asarray(arr))
        if str(self.device).startswith('cuda'):
            tensor = tensor.pin_memory().to(self.device, non_blocking=True)
        else:
            tensor = tensor.to(self.device)
        return tensor

    def _recurrent_actor_after_burnin(self, actor_obs, burn_in,
                                      deterministic=False):
        if burn_in > 0:
            with torch.no_grad():
                _, _, _, hidden = self.actor(
                    actor_obs[:, :burn_in],
                    hidden=None,
                    deterministic=deterministic)
            hidden = hidden.detach()
            return self.actor(
                actor_obs[:, burn_in:],
                hidden=hidden,
                deterministic=deterministic)
        return self.actor(actor_obs, hidden=None, deterministic=deterministic)

    def _recurrent_critic_after_burnin(
            self, critic, critic_obs, action, burn_in, train_action=None):
        if burn_in > 0:
            with torch.no_grad():
                _, _, hidden = critic(
                    critic_obs[:, :burn_in],
                    action[:, :burn_in],
                    hidden=None,
                    return_hidden=True,
                )
            hidden = tuple(h.detach() for h in hidden)
            eval_action = (
                action[:, burn_in:] if train_action is None else train_action)
            return critic(
                critic_obs[:, burn_in:],
                eval_action,
                hidden=hidden,
            )
        eval_action = action if train_action is None else train_action
        return critic(critic_obs, eval_action, hidden=None)

    def _update_sequence(self, batch):
        """Sequence QR-SAC update for recurrent actors.

        Replay returns env-contiguous windows from the flat replay table. The
        burn-in slice warms the GRU hidden state with no gradient; losses are
        computed only on the post-burn-in train slice.
        """
        if not self._actor_is_recurrent:
            raise RuntimeError('Sequence batches require a recurrent actor')

        self._apply_lr_schedule()
        self._apply_alpha_schedule()

        obs = self._batch_tensor(batch['obs']).float()
        action = self._batch_tensor(batch['action']).float()
        reward = self._batch_tensor(batch['reward']).float().unsqueeze(-1)
        next_obs = self._batch_tensor(batch['next_obs']).float()
        done = self._batch_tensor(batch['done']).float().unsqueeze(-1)
        gamma_n = self._batch_tensor(batch['gamma_n']).float().unsqueeze(-1)

        B, T = obs.shape[:2]
        burn_in = int(getattr(self.config, 'gru_burn_in', 16))
        burn_in = max(0, min(burn_in, T - 1))
        train_len = T - burn_in
        alpha = self.log_alpha.exp().detach()

        train_obs = obs[:, burn_in:]
        train_next_obs = next_obs[:, burn_in:]
        train_action = action[:, burn_in:]
        train_reward = reward[:, burn_in:]
        train_done = done[:, burn_in:]
        train_gamma_n = gamma_n[:, burn_in:]

        train_critic_obs = self._critic_obs(train_obs)
        train_next_critic_obs = self._critic_obs(train_next_obs)
        flat_train_obs = train_critic_obs.reshape(B * train_len, -1)
        flat_train_next_obs = train_next_critic_obs.reshape(B * train_len, -1)
        flat_train_action = train_action.reshape(B * train_len, -1)
        flat_reward = train_reward.reshape(B * train_len, 1)
        flat_done = train_done.reshape(B * train_len, 1)
        flat_gamma_n = train_gamma_n.reshape(B * train_len, 1)

        with torch.no_grad():
            target_obs_sequence = batch.get('target_obs_sequence')
            metrics_target_lookahead = 0.0
            if target_obs_sequence is not None:
                target_obs_sequence = self._batch_tensor(
                    target_obs_sequence).float()
                lookahead = int(np.asarray(
                    batch.get('target_lookahead',
                              target_obs_sequence.shape[1] - T)).item())
                lookahead = max(0, min(lookahead, target_obs_sequence.shape[1] - T))
                metrics_target_lookahead = float(lookahead)
                target_actor_obs = self._actor_obs(target_obs_sequence)
                target_action_all, target_log_prob_all = self.actor(
                    target_actor_obs, hidden=None, deterministic=False)[:2]
                next_action = target_action_all[
                    :, lookahead + burn_in:lookahead + T]
                next_log_prob = target_log_prob_all[
                    :, lookahead + burn_in:lookahead + T]
                if self._critic_is_recurrent:
                    target_critic_obs = self._critic_obs(target_obs_sequence)
                    tq1_all, tq2_all = self.critic_target(
                        target_critic_obs, target_action_all)
                    tq1 = tq1_all[:, lookahead + burn_in:lookahead + T]
                    tq2 = tq2_all[:, lookahead + burn_in:lookahead + T]
                    tq1 = tq1.reshape(B * train_len, -1)
                    tq2 = tq2.reshape(B * train_len, -1)
                else:
                    tq1 = tq2 = None
                metrics_target_exact = 1.0
            else:
                next_actor_obs = self._actor_obs(next_obs)
                next_action_all, next_log_prob_all = self.actor(
                    next_actor_obs, hidden=None, deterministic=False)[:2]
                next_action = next_action_all[:, burn_in:]
                next_log_prob = next_log_prob_all[:, burn_in:]
                if self._critic_is_recurrent:
                    tq1, tq2 = self._recurrent_critic_after_burnin(
                        self.critic_target,
                        self._critic_obs(next_obs),
                        next_action_all,
                        burn_in,
                    )
                    tq1 = tq1.reshape(B * train_len, -1)
                    tq2 = tq2.reshape(B * train_len, -1)
                else:
                    tq1 = tq2 = None
                metrics_target_exact = 0.0
            next_action = next_action.reshape(B * train_len, -1)
            next_log_prob = next_log_prob.reshape(B * train_len, 1)
            if not self._critic_is_recurrent:
                tq1, tq2 = self.critic_target(flat_train_next_obs, next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = flat_reward + flat_gamma_n * (1 - flat_done) * (
                target_quantiles - alpha * next_log_prob
            )

        if self._critic_is_recurrent:
            q1_quantiles, q2_quantiles = self._recurrent_critic_after_burnin(
                self.critic,
                self._critic_obs(obs),
                action,
                burn_in,
            )
            q1_quantiles = q1_quantiles.reshape(B * train_len, -1)
            q2_quantiles = q2_quantiles.reshape(B * train_len, -1)
        else:
            q1_quantiles, q2_quantiles = self.critic(
                flat_train_obs, flat_train_action)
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
            'q1_max': q1_quantiles.max().item(),
            'q_target_std': target_quantiles.std().item(),
            'critic_grad_norm': critic_grad_norm,
            'seq_batch_size': float(B),
            'seq_len': float(T),
            'seq_burn_in': float(burn_in),
            'seq_train_steps': float(B * train_len),
            'seq_target_exact': metrics_target_exact,
            'seq_target_lookahead': metrics_target_lookahead,
            'critic_recurrent': float(self._critic_is_recurrent),
        }

        if self._update_count % self.config.policy_freq == 0:
            actor_obs = self._actor_obs(obs)
            new_action, log_prob, _, _ = self._recurrent_actor_after_burnin(
                actor_obs, burn_in, deterministic=False)
            new_action = new_action.reshape(B * train_len, -1)
            log_prob = log_prob.reshape(B * train_len, 1)
            if self._critic_is_recurrent:
                new_action_seq = new_action.reshape(B, train_len, -1)
                q1_new, q2_new = self._recurrent_critic_after_burnin(
                    self.critic,
                    self._critic_obs(obs),
                    action,
                    burn_in,
                    train_action=new_action_seq,
                )
                q1_new = q1_new.reshape(B * train_len, -1)
                q2_new = q2_new.reshape(B * train_len, -1)
            else:
                q1_new, q2_new = self.critic(flat_train_obs, new_action)
            q_new = torch.min(q1_new.mean(dim=-1, keepdim=True),
                              q2_new.mean(dim=-1, keepdim=True))
            actor_loss = (alpha * log_prob - q_new).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            actor_grad_clip = getattr(self.config, 'actor_grad_clip', 0)
            if actor_grad_clip > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), actor_grad_clip).item()
            self.actor_optimizer.step()

            if self.alpha_auto:
                alpha_loss = -(self.log_alpha.exp() * (
                    log_prob.detach() + self.target_entropy)).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics['alpha_loss'] = alpha_loss.item()
            else:
                metrics['alpha_loss'] = 0.0

            metrics.update({
                'actor_loss': actor_loss.item(),
                'alpha': self.log_alpha.exp().item(),
                'log_prob': log_prob.mean().item(),
                'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
                'actor_grad_norm': actor_grad_norm,
            })
            if self.alpha_auto:
                metrics['alpha_floor'] = math.exp(self.log_alpha_min)
            self._soft_update()

        return metrics

    def update(self, batch):
        """One gradient step of QR-SAC.

        Args:
            batch: dict with 'obs', 'action', 'reward', 'next_obs', 'done', 'gamma_n'

        Returns:
            dict of training metrics
        """
        if bool(batch.get('is_sequence', False)):
            return self._update_sequence(batch)

        self._apply_lr_schedule()
        self._apply_alpha_schedule()

        obs = torch.from_numpy(batch['obs']).pin_memory().to(self.device, non_blocking=True)
        action = torch.from_numpy(batch['action']).pin_memory().to(self.device, non_blocking=True)
        reward = torch.from_numpy(batch['reward']).unsqueeze(-1).pin_memory().to(self.device, non_blocking=True)
        next_obs = torch.from_numpy(batch['next_obs']).pin_memory().to(self.device, non_blocking=True)
        done = torch.from_numpy(batch['done']).unsqueeze(-1).pin_memory().to(self.device, non_blocking=True)
        gamma_n = torch.from_numpy(batch['gamma_n']).unsqueeze(-1).pin_memory().to(self.device, non_blocking=True)

        alpha = self.log_alpha.exp().detach()

        # --- Critic update ---
        with torch.no_grad():
            _actor_out = self.actor(self._actor_obs(next_obs))
            next_action, next_log_prob = _actor_out[0], _actor_out[1]
            tq1, tq2 = self.critic_target(self._critic_obs(next_obs), next_action)
            target_quantiles = torch.min(tq1, tq2)
            target_quantiles = reward + gamma_n * (1 - done) * (
                target_quantiles - alpha * next_log_prob
            )
            # Paper: no Q-value clamping
            # target_quantiles = target_quantiles.clamp(-200.0, self.TARGET_CLAMP_MAX)

        q1_quantiles, q2_quantiles = self.critic(self._critic_obs(obs), action)

        critic_loss1 = quantile_huber_loss(
            q1_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )
        critic_loss2 = quantile_huber_loss(
            q2_quantiles, target_quantiles, self.critic.taus, self.config.kappa
        )
        critic_loss = critic_loss1 + critic_loss2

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
            'critic_loss': critic_loss.item(),
            'q1_mean': q1_quantiles.mean().item(),
            'q2_mean': q2_quantiles.mean().item(),
            'q1_max': q1_quantiles.max().item(),
            'q_target_std': target_quantiles.std().item(),
            'critic_grad_norm': critic_grad_norm,
        }

        # --- Actor + Alpha update (delayed) ---
        if self._update_count % self.config.policy_freq == 0:
            _actor_out = self.actor(self._actor_obs(obs))
            new_action, log_prob = _actor_out[0], _actor_out[1]

            q1_new, q2_new = self.critic(self._critic_obs(obs), new_action)
            q_new = torch.min(q1_new.mean(dim=-1, keepdim=True),
                              q2_new.mean(dim=-1, keepdim=True))
            actor_loss = (alpha * log_prob - q_new).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = 0.0
            actor_grad_clip = getattr(self.config, 'actor_grad_clip', 0)
            if actor_grad_clip > 0:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), actor_grad_clip
                ).item()
            self.actor_optimizer.step()

            # Alpha update
            if self.alpha_auto:
                alpha_loss = -(self.log_alpha.exp() * (log_prob.detach() + self.target_entropy)).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.log_alpha_min)
                metrics['alpha_loss'] = alpha_loss.item()
            else:
                metrics['alpha_loss'] = 0.0

            metrics.update({
                'actor_loss': actor_loss.item(),
                'alpha': self.log_alpha.exp().item(),
                'log_prob': log_prob.mean().item(),
                'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
                'actor_grad_norm': actor_grad_norm,
            })
            if self.alpha_auto:
                metrics['alpha_floor'] = math.exp(self.log_alpha_min)

            # Soft update target networks
            self._soft_update()

        return metrics

    def bc_pretrain(self, replay_buffer, num_steps=2000, batch_size=256):
        """Behavioral cloning pre-training — DISABLED in v26c."""
        print("[BC] v26c: BC warmstart disabled (action space mismatch fix)")
        return 0.0

    def _soft_update(self):
        """Polyak averaging for target network."""
        tau = self.config.tau
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.mul_(1.0 - tau).add_(tau * param.data)

    def save(self, path, extra=None):
        """Save agent state."""
        cfg = self.config
        state = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'update_count': self._update_count,
            'global_step': self._global_step,
            'config_snapshot': {
                'obs_dim': self.obs_dim,
                'action_dim': self.action_dim,
                'hidden_dim': cfg.hidden_dim,
                'num_hidden_layers': getattr(cfg, 'num_hidden_layers', 4),
                'num_quantiles': getattr(cfg, 'num_quantiles', None),
                'weight_init': getattr(cfg, 'weight_init', 'orthogonal'),
                'alpha_auto': self.alpha_auto,
                'critic_layernorm': getattr(cfg, 'critic_layernorm', False),
                'actor_dropout': getattr(cfg, 'actor_dropout', 0.0),
                'actor_arch': getattr(cfg, 'actor_arch', 'mlp'),
                'use_gru': getattr(cfg, 'use_gru', False),
                'gru_hidden_dim': getattr(cfg, 'gru_hidden_dim', None),
                'gru_obs_projection_dim': getattr(cfg, 'gru_obs_projection_dim', None),
                'gru_seq_len': getattr(cfg, 'gru_seq_len', None),
                'gru_burn_in': getattr(cfg, 'gru_burn_in', None),
                'gru_sequence_batch_size': getattr(
                    cfg, 'gru_sequence_batch_size', None),
                'critic_use_gru': getattr(cfg, 'critic_use_gru', None),
                'critic_gru_hidden_dim': getattr(
                    cfg, 'critic_gru_hidden_dim', None),
                'deepsets_ego_proj_dim': getattr(
                    cfg, 'deepsets_ego_proj_dim', None),
                'deepsets_ghost_proj_dim': getattr(
                    cfg, 'deepsets_ghost_proj_dim', None),
                'deepsets_phi_hidden': getattr(
                    cfg, 'deepsets_phi_hidden', None),
                'deepsets_phi_layers': getattr(
                    cfg, 'deepsets_phi_layers', None),
                'social_branch_enabled': getattr(cfg, 'social_branch_enabled', False),
                'social_base_obs_dim': getattr(cfg, 'social_base_obs_dim', None),
                'social_obs_dim': getattr(cfg, 'social_obs_dim', None),
                'social_hidden_dim': getattr(cfg, 'social_hidden_dim', None),
                'social_num_layers': getattr(cfg, 'social_num_layers', None),
                'sim_fps': getattr(cfg, 'sim_fps', None),
                'max_steps': getattr(cfg, 'max_steps', None),
                'steer_only': getattr(cfg, 'steer_only', False),
                'use_delta_steer': getattr(cfg, 'use_delta_steer', False),
                'delta_steer_scale': getattr(cfg, 'delta_steer_scale', None),
                'delta_accel_scale': getattr(cfg, 'delta_accel_scale', None),
                'max_delta_steer': getattr(cfg, 'max_delta_steer', None),
                'free_steer': getattr(cfg, 'free_steer', False),
                'terminate_on_collision': getattr(cfg, 'terminate_on_collision', True),
                'terminate_on_off_track': getattr(cfg, 'terminate_on_off_track', True),
                'terminate_on_wall_contact': getattr(cfg, 'terminate_on_wall_contact', True),
                'terminate_on_impact': getattr(cfg, 'terminate_on_impact', True),
                'terminate_on_hard_out_of_bounds': getattr(cfg, 'terminate_on_hard_out_of_bounds', False),
                'off_track_jam_steps': getattr(cfg, 'off_track_jam_steps', 0),
                'wall_contact_jam_steps': getattr(cfg, 'wall_contact_jam_steps', 0),
                'stuck_speed_kmh': getattr(cfg, 'stuck_speed_kmh', None),
                'stuck_steps': getattr(cfg, 'stuck_steps', None),
                'pos_stuck_dist': getattr(cfg, 'pos_stuck_dist', None),
                'pos_stuck_steps': getattr(cfg, 'pos_stuck_steps', None),
                'no_progress_steps': getattr(cfg, 'no_progress_steps', None),
                'no_progress_threshold_m': getattr(cfg, 'no_progress_threshold_m', None),
                'scenario_reset_on_any_done': getattr(cfg, 'scenario_reset_on_any_done', False),
                'teleport_reset_on_done': getattr(cfg, 'teleport_reset_on_done', False),
            },
        }
        if self.alpha_optimizer is not None:
            state['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load(self, path, resume_optimizers=True):
        """Load agent state."""
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.critic_target.load_state_dict(ckpt['critic_target'])
        if self.alpha_auto:
            self.log_alpha.data.copy_(ckpt['log_alpha'].to(self.device))
        self._update_count = ckpt.get('update_count', 0)
        self._global_step = ckpt.get('global_step', 0)
        if resume_optimizers:
            try:
                self.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
                self.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
                if self.alpha_optimizer is not None and 'alpha_optimizer' in ckpt:
                    self.alpha_optimizer.load_state_dict(ckpt['alpha_optimizer'])
            except (ValueError, RuntimeError, KeyError) as e:
                print(f'[load] optimizer load skipped (will re-init): {e}',
                      flush=True)

    def transplant_load(self, path, old_obs_dim=377):
        """Load weights from a smaller obs_dim checkpoint into expanded architecture.

        Zero-initializes the new input dimensions so the pretrained policy
        is preserved at load time. Optimizers are reset (new architecture).

        v48: 377→407 (30 obstacle dims: 10 slots × 3 features appended at end).

        Ghost-residual mode: solo actor weights → frozen sub-module
        (GhostResidualActor.solo_actor) with no padding; residual branch
        keeps its small init. Critic still gets the standard padded transplant.
        """
        ckpt = torch.load(path, map_location=self.device)

        def _copy_linear_weight(old_w, new_w):
            patched = torch.zeros_like(new_w)
            old_w = old_w.to(device=new_w.device, dtype=new_w.dtype)
            rows = min(old_w.shape[0], new_w.shape[0])
            cols = min(old_w.shape[1], new_w.shape[1])
            patched[:rows, :cols] = old_w[:rows, :cols]
            return patched

        def _copy_weight_by_cols(old_w, new_w, col_pairs):
            patched = torch.zeros_like(new_w)
            old_w = old_w.to(device=new_w.device, dtype=new_w.dtype)
            rows = min(old_w.shape[0], new_w.shape[0])
            for old_col, new_col in col_pairs:
                if old_col < old_w.shape[1] and new_col < new_w.shape[1]:
                    patched[:rows, new_col] = old_w[:rows, old_col]
            return patched

        def _legacy_3rail_to_5rail_pairs():
            # Base ego mapping: A+B unchanged, old center/left/right lookahead
            # maps into new center/road-left/road-right, D+E shifts after 900.
            pairs = [(i, i) for i in range(38)]
            for p in range(60):
                old = 38 + p * 9
                new = 38 + p * 15
                for k in range(3):
                    pairs.append((old + k, new + 6 + k))      # center
                    pairs.append((old + 3 + k, new + 3 + k))  # road_left
                    pairs.append((old + 6 + k, new + 9 + k))  # road_right
            for k in range(4):
                pairs.append((578 + k, 938 + k))
            return pairs

        def _copy_ego_projection_weight(old_w, new_w, *, actor_side):
            from morai_rl.features import (
                ACTOR_OBS_DIM_NO_TIRE, ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5,
                NON_TIRE_OBS_INDICES, NON_TIRE_OBS_INDICES_LOOKAHEAD5,
                OBS_DIM, OBS_DIM_LOOKAHEAD5,
            )
            if actor_side:
                if (old_w.shape[1] == ACTOR_OBS_DIM_NO_TIRE and
                        new_w.shape[1] == ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5):
                    old_actor_col = {
                        base_idx: col
                        for col, base_idx in enumerate(NON_TIRE_OBS_INDICES)
                    }
                    new_actor_col = {
                        base_idx: col
                        for col, base_idx
                        in enumerate(NON_TIRE_OBS_INDICES_LOOKAHEAD5)
                    }
                    pairs = []
                    for old_base, new_base in _legacy_3rail_to_5rail_pairs():
                        if old_base in old_actor_col and new_base in new_actor_col:
                            pairs.append((old_actor_col[old_base],
                                          new_actor_col[new_base]))
                    return _copy_weight_by_cols(old_w, new_w, pairs)
            elif old_w.shape[1] == OBS_DIM and new_w.shape[1] == OBS_DIM_LOOKAHEAD5:
                return _copy_weight_by_cols(
                    old_w, new_w, _legacy_3rail_to_5rail_pairs())
            return _copy_linear_weight(old_w, new_w)

        if ('ego_proj.0.weight' in ckpt.get('actor', {}) and
                'ghost_encoder.phi.0.weight' in ckpt.get('actor', {})):
            actor_sd = ckpt['actor']
            actor_new = self.actor.state_dict()
            actor_old_ego_dim = int(actor_sd['ego_proj.0.weight'].shape[1])
            source_actor_recurrent = any(k.startswith('gru.') for k in actor_sd)
            if self._actor_is_recurrent and not source_actor_recurrent:
                patched_actor = {
                    k: v.detach().clone() for k, v in actor_new.items()
                }
                for key, old_val in actor_sd.items():
                    if key not in patched_actor:
                        continue
                    new_val = patched_actor[key]
                    if key == 'ego_proj.0.weight':
                        patched_actor[key] = _copy_ego_projection_weight(
                            old_val, new_val, actor_side=True)
                    elif key == 'trunk.0.weight':
                        # TemporalDeepSets appends GRU hidden columns to the
                        # DeepSets feature input. Copy the old current-feature
                        # columns and leave GRU columns at zero so the initial
                        # policy matches the feed-forward checkpoint.
                        patched_actor[key] = _copy_linear_weight(old_val, new_val)
                    elif old_val.shape == new_val.shape:
                        patched_actor[key] = old_val.to(
                            device=new_val.device, dtype=new_val.dtype)
                self.actor.load_state_dict(patched_actor)
            else:
                actor_sd['ego_proj.0.weight'] = _copy_ego_projection_weight(
                    actor_sd['ego_proj.0.weight'],
                    actor_new['ego_proj.0.weight'],
                    actor_side=True)
                self.actor.load_state_dict(actor_sd)

            critic_old_ego_dim = int(
                ckpt['critic']['q1.ego_proj.0.weight'].shape[1])
            for ckpt_key, module in [('critic', self.critic),
                                      ('critic_target', self.critic_target)]:
                sd = ckpt[ckpt_key]
                new_sd = module.state_dict()
                for prefix in ('q1', 'q2'):
                    wk = f'{prefix}.ego_proj.0.weight'
                    sd[wk] = _copy_ego_projection_weight(
                        sd[wk], new_sd[wk], actor_side=False)
                module.load_state_dict(sd)

            self.log_alpha.data.copy_(ckpt['log_alpha'].to(self.device))
            self._update_count = ckpt.get('update_count', 0)
            self._global_step = ckpt.get('global_step', 0)
            target_arch = 'TemporalDeepSets' if self._actor_is_recurrent else 'DeepSets'
            print(f"[Transplant] Loaded DeepSets into {target_arch} {path} "
                  f"(actor ego {actor_old_ego_dim} -> {self.actor.ego_dim}, "
                  f"critic ego {critic_old_ego_dim} -> "
                  f"{self.critic.q1.ego_dim}, full_obs -> {self.obs_dim})")
            print(f"[Transplant] global_step={self._global_step}, "
                  f"update_count={self._update_count}")
            return

        if getattr(self, 'ghost_residual', False):
            # Solo state actor (582 dim) → GhostResidualActor.solo_actor
            info = self.actor.load_solo_checkpoint(path, strict=False)
            print(f"[GhostResidual] solo_actor loaded "
                  f"(missing={len(info['missing_keys'])} "
                  f"unexpected={len(info['unexpected_keys'])})")
        else:
            # --- Actor: trunk.0.weight transplant. Use actor's actual input
            # dim (post tire-slicing) instead of self.obs_dim — ckpt may have
            # 569 (asym solo) and new actor may be 569/570/etc. Pad zeros for
            # any new cols (e.g., target dim).
            sd = ckpt['actor']
            old_w = sd['trunk.0.weight']
            actor_input_dim = self.actor.trunk[0].in_features
            new_w = torch.zeros(old_w.shape[0], actor_input_dim,
                                dtype=old_w.dtype, device=old_w.device)
            copy_cols = min(old_obs_dim, actor_input_dim)
            new_w[:, :copy_cols] = old_w[:, :copy_cols]
            sd['trunk.0.weight'] = new_w
            self.actor.load_state_dict(sd)

        # --- Critic + Target: first layer is (hidden_dim, old_obs_dim + action_dim) ---
        # For multi-ghost (and any case where actor and critic have different
        # input dims), auto-detect critic's old obs dim from the ckpt itself:
        # solo asym ckpt has actor input 569 (no-tire) but critic input 582
        # (full ego). Falling back to actor's old_obs_dim breaks the column copy.
        critic_old_first = ckpt['critic']['q1.net.0.weight']
        critic_old_obs_dim = critic_old_first.shape[1] - self.action_dim
        for ckpt_key, module in [('critic', self.critic),
                                  ('critic_target', self.critic_target)]:
            sd = ckpt[ckpt_key]
            for prefix in ['q1.net.0', 'q2.net.0']:
                wk = f'{prefix}.weight'
                old_cw = sd[wk]  # (2048, critic_old_obs_dim + action_dim)
                new_cw = torch.zeros(old_cw.shape[0], self.obs_dim + self.action_dim,
                                     dtype=old_cw.dtype, device=old_cw.device)
                # Copy obs weights (first critic_old_obs_dim columns)
                new_cw[:, :critic_old_obs_dim] = old_cw[:, :critic_old_obs_dim]
                # Copy action weights (last action_dim columns) to new position
                new_cw[:, self.obs_dim:] = old_cw[:, critic_old_obs_dim:]
                sd[wk] = new_cw
            module.load_state_dict(sd)

        # --- Metadata ---
        self.log_alpha.data.copy_(ckpt['log_alpha'].to(self.device))
        self._update_count = ckpt.get('update_count', 0)
        self._global_step = ckpt.get('global_step', 0)

        print(f"[Transplant] Loaded {path} "
              f"(actor old {old_obs_dim}, critic old {critic_old_obs_dim} → {self.obs_dim})")
        if not getattr(self, 'ghost_residual', False):
            print(f"[Transplant] Actor trunk.0: {new_w.shape}, "
                  f"Critic q1.net.0: {new_cw.shape}")
        else:
            print(f"[Transplant] Critic q1.net.0: {new_cw.shape} "
                  f"(actor={type(self.actor).__name__}, solo loaded separately)")
        print(f"[Transplant] global_step={self._global_step}, "
              f"update_count={self._update_count}")
