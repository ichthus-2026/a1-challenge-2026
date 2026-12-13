"""
GT Sophy QR-SAC Configuration

Phase-specific hyperparameters for QR-SAC racing agent.
"""


class GTSophyConfig:
    """Phase 1: Solo time trial QR-SAC hyperparameters.

    v31a: GT Sophy-faithful network scaling (4횞2048, LR 2.5e-5, fixed alpha).
    """

    # --- Environment ---
    obs_dim: int = 573            # MORAI solo numeric feature dim
    action_dim: int = 2           # [steer, accel] or 1 if steer_only
    steer_only: bool = False      # curriculum: RL learns steer only, speed from curvature controller
    num_envs: int = 20
    max_steps: int = 6000         # per episode (~5min at 20 FPS)
    lap_limit: float = 0.0        # truncate after completed laps if >0
    lap_limit_car_idx: int = -1   # if >=0, only this car idx can trigger lap_limit
    sim_fps: int = 20
    # FSVA/state-only timing adaptation. Keep simulator in fixed-step mode,
    # but hold each policy action across several raw simulator ticks and
    # optionally delay the raw control application by a sampled tick count.
    policy_hold_steps: int = 1
    # Timing modes:
    # - fixed_hold: legacy, policy_hz = sim_fps / policy_hold_steps
    # - fractional_sensor_policy: raw sim ticks and policy/sensor cadence are
    #   decoupled, e.g. 50Hz sim with 30Hz VehicleInfo/policy transitions.
    timing_mode: str = 'fixed_hold'
    sim_tick_hz: float = 0.0
    sensor_hz: float = 0.0
    policy_hz: float = 0.0
    fixed_step_steer_interp: str = 'hold'  # hold or linear
    raw_action_delay_prob: float = 0.0
    raw_action_delay_min_ticks: int = 0
    raw_action_delay_max_ticks: int = 0
    raw_action_delay_mode: str = 'late_apply'  # late_apply, skip_on_delay, latest_ready
    # Policy-step action delay measured from competition VehicleInfo/ManualControl
    # echo. This delays whole policy decisions, unlike raw_action_delay which
    # delays controls inside a fixed-step policy hold window.
    policy_action_delay_prob: float = 0.0
    policy_action_delay_mode: str = 'latest_ready'  # latest_ready or late_apply
    policy_action_delay_min_steps: int = 0
    policy_action_delay_max_steps: int = 0
    policy_action_delay_tail_prob: float = 0.0
    policy_action_delay_tail_min_steps: int = 0
    policy_action_delay_tail_max_steps: int = 0
    initial_speed_kmh: float = 50.0  # v34a: rolling start (v29b proven)
    track_data_path: str = None      # explicit TrackGeometry JSON; None uses env/default
    pitin_track_data_path: str = None  # optional pit-in TrackGeometry JSON branch
    pitout_track_data_path: str = None  # optional pit-out TrackGeometry JSON branch

    # --- QR-SAC ---
    num_quantiles: int = 32       # N for quantile regression
    gamma: float = 0.99           # v31: GT Sophy ~0.9896, shorter horizon
    tau: float = 0.005            # target network soft update
    actor_lr: float = 2.5e-5     # GT Sophy paper (Extended Data Table 1)
    critic_lr: float = 2.5e-5    # GT Sophy paper (v34a5 validated: same as actor_lr)
    alpha_lr: float = 1e-4        # only used if alpha_auto=True
    alpha_min: float = 1e-5       # floor for auto-alpha (low ??let optimizer decide)
    alpha_auto: bool = False      # v31: fixed alpha (GT Sophy)
    alpha_fixed: float = 0.01     # v31: GT Sophy entropy coefficient
    alpha_init: float = None      # disabled ??use alpha_fixed from RL start
    alpha_warmup_steps: int = 0   # no warmup
    target_entropy: float = -2.0  # = -action_dim
    policy_freq: int = 2          # actor update every N critic updates
    gradient_steps: int = 2       # UTD=2
    critic_grad_clip: float = 1.0
    actor_grad_clip: float = 1.0  # v31: actor gradient clipping
    kappa: float = 1.0            # Huber loss threshold

    # --- v30 Improvements (kept for compatibility) ---
    collision_per_step_penalty: float = 10.0
    collision_wall_dist_threshold: float = 0.5
    lr_decay_start: int = 2_000_000   # v31: adjusted for lower base LR
    lr_decay_end: int = 10_000_000
    lr_decay_min: float = 5e-6        # v31: half of base LR
    alpha_schedule_step: int = 1_000_000
    alpha_min_final: float = 0.001

    # --- Replay Buffer ---
    replay_buffer_size: int = 1_000_000  # v37: 5M??M (20 envs can't fill, stale data dilutes)
    batch_size: int = 512         # v31: GT Sophy (was 256)
    learning_starts: int = 100_000  # v31: larger net needs more warmup (was 50K)
    n_step: int = 7               # GT Sophy

    # --- Secondary Replay Buffer (v32: GT Sophy) ---
    secondary_buffer_size: int = 100_000    # GT Sophy: 100K
    secondary_sampling_ratio: float = 0.2   # GT Sophy: 20% of batch from secondary
    secondary_min_progress: float = 0.9     # v37: 0.5??.9 (almost all eps qualified, signal diluted)
    scenario_erb_enabled: bool = False
    scenario_erb_capacity: int = 1_000_000
    scenario_erb_warmup: int = 50_000

    # --- Exploration (pre-learning_starts) ---
    exploration_steer_std: float = 0.15
    exploration_accel_mean: float = 0.4
    exploration_accel_std: float = 0.25

    # --- Network (v31: GT Sophy scale) ---
    hidden_dim: int = 2048        # v31: GT Sophy (was 256)
    num_hidden_layers: int = 4    # v31: GT Sophy (was hardcoded 2)
    weight_init: str = 'orthogonal'  # v31: 'default', 'orthogonal', 'xavier'
    critic_layernorm: bool = False   # LayerNorm on critic MLP (Q-value stabilization)
    actor_dropout: float = 0.0       # Dropout on actor MLP (GT Sophy: 0.1)
    actor_log_std_min: float = -5.0
    actor_log_std_max: float = 2.0
    social_branch_enabled: bool = False
    social_base_obs_dim: int = 573
    social_obs_dim: int = 36
    social_hidden_dim: int = 256
    social_num_layers: int = 2

    # --- Steering semantics ---
    # Canonical MORAI learner control is delta steering only.
    # Legacy absolute/free-steer modes are retired and kept only as
    # compatibility fields in old checkpoints/configs.
    use_delta_steer: bool = True
    delta_steer_scale: float = 0.05
    delta_accel_scale: float = 0.05
    max_delta_steer: float = 0.028  # v34: ~40 deg/s at 20Hz
    free_steer: bool = False

    # --- Training ---
    total_timesteps: int = 50_000_000
    save_interval: int = 500_000
    log_interval: int = 5_000
    eval_interval: int = 100_000

    # --- CARLA ---
    carla_path: str = ''
    spawn_idx: int = 0  # fixed spawn for Phase 1A, -1 for random

    # --- Auto Curriculum (v49: geometric ??racing line auto-transition) ---
    curriculum_grad_coll_pct: float = 0.0     # graduation threshold: collision == 0%
    curriculum_grad_window: int = 10           # consecutive log_intervals (10 횞 5K = 50K steps)
    curriculum_warmup_steps: int = 50_000      # post-transition warmup (policy inference, no gradient)

    # --- Termination / Reset Policy ---
    terminate_on_collision: bool = True
    terminate_on_off_track: bool = True
    terminate_on_wall_contact: bool = True
    terminate_on_impact: bool = True
    terminate_on_hard_out_of_bounds: bool = False
    off_track_jam_steps: int = 0
    wall_contact_jam_steps: int = 0
    stuck_speed_kmh: float = 10.0
    stuck_steps: int = 3
    pos_stuck_dist: float = 2.0
    pos_stuck_steps: int = 10
    no_progress_steps: int = 200
    no_progress_threshold_m: float = 2.0
    hard_out_of_bounds_sdf: float = -3.0
    hard_out_of_bounds_source: str = 'road_area'  # road_area or total_area
    scenario_reset_on_any_done: bool = False
    scenario_reset_alive_threshold: int = 0
    teleport_reset_on_done: bool = False

    # --- Multi-Car Reward Tuning ---
    reward_collision_weight: float = 6.0
    reward_collision_velocity_weight: float = 0.5
    # Passing bonus (GT Sophy Nature 2022 / paper 2504.09021 r^t).
    # Active when opponent falls within [rear_m, front_m] on ?p = ego_s - opp_s.
    reward_passing_weight: float = 3.0
    reward_passing_window_rear_m: float = -20.0
    reward_passing_window_front_m: float = 40.0
    reward_steer_change_weight: float = 0.0
    reward_steer_history_weight: float = 0.0
    reward_steer_history_sharpness: float = 40.0
    reward_steer_history_offset: float = 0.10
    reward_steer_history_deadzone: float = 0.04
    reward_offtrack_mode: str = 'quad_kmh'
    reward_wall_mode: str = 'quad_kmh'
    reward_offtrack_linear_weight: float = 1.0
    reward_wall_linear_weight: float = 2.0
    reward_road_exit_step_penalty: float = 0.0
    reward_recovery_sdf_weight: float = 0.0
    reward_recovery_sdf_delta_cap: float = 1.0
    reward_total_exit_step_penalty: float = 0.0
    reward_total_exit_speed_weight: float = 0.0
    reward_total_exit_depth_weight: float = 0.0
    reward_lap_complete_bonus: float = 0.0
    reward_finish_bonus: float = 0.0
    reward_reset_penalty: float = 12.0
    reward_dirty_pass_window_steps: int = 20
    reward_dirty_pass_min_rel_speed_kmh: float = 20.0
    reward_dirty_pass_penalty: float = 0.0
    multicar_overtake_logging: bool = True
    reset_penalty_on_stuck: bool = True
    learner_car_idx: int = -1
    opponent_policy: str = 'frozen'
    mc7_spawn_template: str = 'phase1'
    teleport_reset_all_on_learner_done: bool = False
    freeze_opponents_on_done: bool = False
    # Auto-teleport opp `opp_pass_respawn_distance_m` ahead of ego when ego
    # overtakes (mirrors duo data-collection behavior). Detection: prev opp
    # forward distance > opp_ahead_threshold_m ??curr < opp_pass_threshold_m.
    opp_pass_respawn_enabled: bool = False
    opp_pass_respawn_distance_m: float = 200.0
    opp_pass_threshold_m: float = -5.0
    opp_ahead_threshold_m: float = 5.0
    opp_pass_cooldown_steps: int = 30
    opp_pass_verbose: bool = False
    spawn_sampler: str = ''
    manual_spawn_path: str = ''
    manual_spawn_extra_prob: float = 0.0
    spawn_yaw_jitter_deg: float = 0.0
    edge_spawn_prob: float = 0.0
    recovery_spawn_prob: float = 0.0
    edge_spawn_lateral_jitter_m: float = 0.6
    recovery_spawn_min_outside_m: float = 1.0
    recovery_spawn_max_outside_m: float = 3.5
    recovery_spawn_total_margin_m: float = 0.5
    recovery_spawn_max_attempts: int = 64
    viewer_spawn_z_lift: float = 0.2
    task_mode: str = ''
    static_obstacle_pass_margin_m: float = 5.0
    static_stabilization_steps: int = 10

    # --- GRU Actor ---
    use_gru: bool = False                 # Enable GRU in actor (False = backward compat)
    gru_hidden_dim: int = 256             # GRU hidden state dimension
    gru_obs_projection_dim: int = 0       # 0 = no projection, >0 = project obs before GRU
    gru_seq_len: int = 32                 # Trajectory window length for sampling
    gru_burn_in: int = 16                 # GRU burn-in steps (no gradient)
    gru_sequence_batch_size: int = 0      # 0 = derive from batch_size/(seq_len-burn_in)
    critic_use_gru: bool = False          # Recurrent critic context for temporal actors
    critic_gru_hidden_dim: int = 256      # 0/None in YAML can use gru_hidden_dim

    # --- DeepSets actor (1vN multi-ghost, permutation-invariant over slots) ---
    actor_arch: str = 'mlp'               # 'mlp', 'deepsets', 'temporal_deepsets', 'single_ghost', or 'temporal_single_ghost'
    deepsets_ego_proj_dim: int = 1024     # Ego branch output dim
    deepsets_ghost_proj_dim: int = 1024   # Ghost (DeepSets) branch output dim
    deepsets_phi_hidden: int = 256        # Shared per-slot phi MLP hidden dim
    deepsets_phi_layers: int = 2          # Shared per-slot phi MLP layers

    # --- Vision asymmetric actor/critic ---
    # First canonical actor-proprio contract is the 582-dim ego-only
    # state-feature base vector: 31 proprio + 7 track-relative +
    # 540 lookahead + 2 context + 2 safe default flags.
    vision_actor_proprio_dim: int = 582
    vision_critic_obs_dim: int = 666
    vision_image_channels: int = 3
    vision_image_height: int = 120
    vision_image_width: int = 160
    vision_image_feat_dim: int = 512
    vision_proprio_hidden_dim: int = 128
    vision_fusion_hidden_dim: int = 512
    vision_gru_hidden_dim: int = 512
    vision_encoder: str = 'small_cnn'
    vision_freeze_encoder: bool = False
    vision_bc_lr: float = 2.5e-5
    vision_bc_grad_clip: float = 10.0
    vision_frozen_solo_residual: bool = False
    vision_base_obs_dim: int = 582
    vision_solo_checkpoint: str = ''
    vision_critic_checkpoint: str = ''
    vision_residual_hidden_dim: int = 512
    vision_residual_num_layers: int = 2
    vision_residual_steer_scale: float = 0.2
    vision_residual_accel_scale: float = 0.3
    vision_gate_init_bias: float = -6.0
    vision_residual_gate_mode: str = 'learned'
    vision_residual_moe_experts: int = 1
    vision_residual_actor_start_steps: int = 100_000
    # When > 0, the residual actor swaps its CNN encoder for a flat-feature
    # adapter (e.g. cached DINOv3 CLS+patch_avg). Input shape becomes (B, F).
    vision_feature_input_dim: int = 0
    # Live DINOv3 forward in the agent: when enabled, raw camera frames are
    # encoded through frozen DINOv3 ViT-S/16 ??768-d (CLS + patch_avg). The
    # replay buffer then stores 768-d features (not images), and the actor
    # runs in feature mode.
    vision_use_dinov3: bool = False
    vision_dinov3_weights: str = ''
    vision_dinov3_image_size: int = 384
    vision_temporal_bc_checkpoint: str = ''
    vision_temporal_bc_initial_log_std: float = -4.0
    vision_temporal_bc_freeze_model: bool = False

    # --- Paths ---
    logdir: str = 'logdir/gtsophy_sac'

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                raise ValueError(f"Unknown config key: {k}")

    def to_dict(self):
        return {k: v for k, v in vars(type(self)).items()
                if not k.startswith('_') and not callable(v)}

    def __repr__(self):
        items = ', '.join(f'{k}={getattr(self, k)!r}' for k in sorted(dir(self))
                          if not k.startswith('_') and not callable(getattr(self, k)))
        return f"GTSophyConfig({items})"
