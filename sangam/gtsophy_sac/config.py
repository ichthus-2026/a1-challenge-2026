"""
GT Sophy QR-SAC Configuration

Phase-specific hyperparameters for QR-SAC racing agent.
"""


class GTSophyConfig:
    """Phase 1: Solo time trial QR-SAC hyperparameters.

    v31a: GT Sophy-faithful network scaling (4×2048, LR 2.5e-5, fixed alpha).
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
    initial_speed_kmh: float = 50.0  # v34a: rolling start (v29b proven)

    # --- QR-SAC ---
    num_quantiles: int = 32       # N for quantile regression
    gamma: float = 0.99           # v31: GT Sophy ~0.9896, shorter horizon
    tau: float = 0.005            # target network soft update
    actor_lr: float = 2.5e-5     # GT Sophy paper (Extended Data Table 1)
    critic_lr: float = 2.5e-5    # GT Sophy paper (v34a5 validated: same as actor_lr)
    alpha_lr: float = 1e-4        # only used if alpha_auto=True
    alpha_min: float = 1e-5       # floor for auto-alpha (low — let optimizer decide)
    alpha_auto: bool = False      # v31: fixed alpha (GT Sophy)
    alpha_fixed: float = 0.01     # v31: GT Sophy entropy coefficient
    alpha_init: float = None      # disabled — use alpha_fixed from RL start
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
    replay_buffer_size: int = 1_000_000  # v37: 5M→1M (20 envs can't fill, stale data dilutes)
    batch_size: int = 512         # v31: GT Sophy (was 256)
    learning_starts: int = 100_000  # v31: larger net needs more warmup (was 50K)
    n_step: int = 7               # GT Sophy

    # --- Secondary Replay Buffer (v32: GT Sophy) ---
    secondary_buffer_size: int = 100_000    # GT Sophy: 100K
    secondary_sampling_ratio: float = 0.2   # GT Sophy: 20% of batch from secondary
    secondary_min_progress: float = 0.9     # v37: 0.5→0.9 (almost all eps qualified, signal diluted)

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
    actor_arch: str = 'mlp'
    deepsets_ego_proj_dim: int = 1024
    deepsets_ghost_proj_dim: int = 1024
    deepsets_phi_hidden: int = 256
    deepsets_phi_layers: int = 2
    # Asymmetric AC: actor sees obs without per-tyre slip dims (default ON for
    # new training; old ckpts will set this False via their config_snapshot).
    actor_strip_slip: bool = True
    actor_slip_indices: tuple = (14, 15, 16, 17, 18, 19, 20, 21)
    assist_wheels_runtime_teacher: bool = True
    launch_bc_steps: int = 0
    launch_bc_weight: float = 0.0
    launch_bc_decay_steps: int = 0
    launch_bc_min_weight: float = 0.0
    hybrid_image_only_steps: int = 0
    hybrid_disable_actor_dropout: bool = False
    hybrid_aux_weight: float = 0.0
    hybrid_branch_hidden_dim: int = 256
    use_aug: bool = False
    image_feat_dim: int = 512
    fused_dim: int = 512
    use_gru: bool = False
    gru_hidden_dim: int = 512
    gru_obs_projection_dim: int = 0
    temporal_single_ghost_ego_dim: int = 0
    temporal_single_ghost_ghost_dim: int = 9
    temporal_single_ghost_full_ego_dim: int = 0
    temporal_single_ghost_actor_obs_dim: int = 0
    vision_seq_len: int = 16
    vision_burn_in: int = 8
    vision_traj_buffer_size: int = 20_000
    vision_centerline_warmup: bool = False
    vision_gt7_actor_track_rel: bool = False
    vision_gt7_actor_centerline_points: int = 0
    vision_gt7_actor_heading_points: int = 0
    vision_gt7_actor_curvature_points: int = 0

    # --- Vision asymmetric actor/critic / residual BC ---
    # Actor-proprio contract for cached vision/residual BC. 582 is the
    # ego-only state feature vector used by the current state-based ghost.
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
    vision_feature_input_dim: int = 0
    vision_region_token_exists_gate_enabled: bool = False
    vision_region_token_exists_gate_mode: str = 'none'
    vision_region_token_exists_gate_threshold: float = 0.5
    vision_region_token_exists_gate_sharpness: float = 20.0
    vision_use_dinov3: bool = False
    vision_dinov3_weights: str = ''
    vision_dinov3_image_size: int = 384

    # --- Sim-to-Real Noise Augmentation ---
    action_delay_prob: float = 0.0   # prob of applying a delayed steer action each step
    action_delay_max_steps: int = 1  # max delayed steer-action age in control decisions
    accel_delay_prob: float = 0.0    # prob of applying delayed accel/brake action each step
    accel_delay_max_steps: int = 1   # max delayed accel-action age in control decisions
    action_hold_prob: float = 0.0    # prob of repeating the previous applied action for a step
    obs_skip_prob: float = 0.0       # prob of returning stale previous obs (frame-drop sim)
    obs_delay_prob: float = 0.0      # prob of returning an older obs from the obs delay buffer
    obs_delay_max_steps: int = 1     # max delayed observation age in control decisions
    policy_hold_steps: int = 1       # control ticks to hold each policy action
    raw_action_delay_prob: float = 0.0  # prob of delaying a new control by raw ticks
    raw_action_delay_min_ticks: int = 0 # min 30Hz ticks to wait before sending control
    raw_action_delay_max_ticks: int = 0 # max 30Hz ticks to wait before sending control
    opponent_raw_action_delay_prob: float = None
    opponent_raw_action_delay_min_ticks: int = None
    opponent_raw_action_delay_max_ticks: int = None
    camera_skew_prev_tick_prob: float = 0.0  # prob of using the previous raw camera frame with current numeric state
    step_obs_sync: bool = False       # opt-in barrier: require fresh vinfo/camera after each control advance
    step_obs_sync_timeout_s: float = 1.0
    step_obs_sync_poll_s: float = 0.01
    timing_step_repeat_prob: float = 0.0  # prob of holding control across >1 raw ticks
    timing_step_repeat_max_steps: int = 1 # max raw ticks per env step when timing repeat triggers
    dt_jitter_sec: float = 0.0       # ±seconds of dt jitter per episode (e.g. 0.005)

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
    spawn_pool_indices = None    # optional filtered solo respawn anchors (0..99)
    spawn_pool_jitter: float = 0.0
    spawn_full_track_random: bool = False
    random_track_grid_snap_enabled: bool = False
    random_track_grid_snap_margin_m: float = 60.0
    random_track_grid_resample_partial_reset: bool = False

    # --- Auto Curriculum (v49: geometric → racing line auto-transition) ---
    curriculum_grad_coll_pct: float = 0.0     # graduation threshold: collision == 0%
    curriculum_grad_window: int = 10           # consecutive log_intervals (10 × 5K = 50K steps)
    curriculum_warmup_steps: int = 50_000      # post-transition warmup (policy inference, no gradient)

    # --- Termination / Reset Policy ---
    terminate_on_collision: bool = False
    terminate_on_off_track: bool = True
    terminate_on_wall_contact: bool = True
    terminate_on_impact: bool = True
    terminate_on_hard_out_of_bounds: bool = False
    off_track_jam_steps: int = 0
    wall_contact_jam_steps: int = 0
    stuck_speed_kmh: float = 10.0
    stuck_steps: int = 3
    stuck_grace_steps: int = 0
    pos_stuck_dist: float = 2.0
    pos_stuck_steps: int = 10
    pos_stuck_learner_steps: int = 0
    pos_stuck_opponent_steps: int = 0
    collision_contact_steps: int = 0
    no_progress_steps: int = 200
    no_progress_threshold_m: float = 2.0
    hard_out_of_bounds_sdf: float = -3.0
    scenario_reset_on_any_done: bool = False
    scenario_reset_alive_threshold: int = 0
    fail_on_transport_error: bool = False
    fail_on_dead_instance: bool = False
    drop_dead_envs: bool = False
    min_active_learner_envs: int = 0

    # --- Multi-Car Reward Tuning ---
    reward_collision_weight: float = 6.0
    reward_collision_velocity_weight: float = 0.5
    reward_collision_contact_weight: float = 0.0
    reward_collision_contact_penalty_steps: int = 0
    reward_collision_block_positive: bool = False
    reward_rear_end_weight: float = 0.5  # legacy alias; prefer reward_collision_velocity_weight
    reward_safe_pass_weight: float = 0.25
    reward_overtaken_weight: float = 0.0
    reward_dirty_pass_weight: float = 0.0
    reward_clean_pass_min_lateral_m: float = 0.0
    reward_clean_pass_collision_cooldown_steps: int = 0
    reward_clean_pass_confirm_steps: int = 3
    reward_overtake_max_lateral_m: float = 8.0
    reward_overtake_max_crossing_delta_m: float = 80.0
    reward_overtake_min_longitudinal_m: float = 5.0
    reward_overtake_max_euclidean_m: float = 35.0
    reward_front_ttc_weight: float = 0.0
    reward_front_ttc_gap_m: float = 35.0
    reward_front_ttc_safe_s: float = 1.5
    reward_front_ttc_min_closing_mps: float = 3.0
    reward_front_ttc_lateral_m: float = 4.0
    reward_front_ttc_max_penalty: float = 5.0
    reward_front_ttc_block_pass_reward: bool = False
    reward_front_ttc_launch_grace_steps: int = 0
    reward_front_ttc_launch_grace_m: float = 0.0
    reward_opponent_launch_grace_steps: int = 0
    reward_opponent_launch_grace_m: float = 0.0
    reward_front_clearance_weight: float = 0.0
    reward_front_clearance_gap_m: float = 100.0
    reward_front_clearance_min_lateral_m: float = 3.0
    reward_front_clearance_safe_lateral_m: float = 5.0
    reward_front_clearance_min_closing_mps: float = 3.0
    reward_front_clearance_max_abs: float = 2.0
    reward_passing_progress_mode: str = 'legacy'
    reward_passing_window_rear_m: float = 20.0
    reward_passing_window_front_m: float = 40.0
    reward_profile: str = 'paper_faithful'
    reward_progress_weight: float = 1.0
    reward_offcourse_weight: float = 0.01
    reward_wall_weight: float = 0.01
    reward_passing_weight: float = 0.5
    reward_speed_weight: float = 0.0
    reward_max_speed_mps: float = 30.0
    reward_tyre_slip_weight: float = 0.25
    reward_tyre_slip_angle_weight: float = 0.0
    reward_rear_slip_ratio_weight: float = 0.0
    reward_tyre_slip_angle_deadzone_rad: float = 0.03
    reward_tyre_slip_ratio_deadzone: float = 0.05
    reward_tyre_slip_speed_floor_mps: float = 5.0
    reward_progress_cap_m = None
    reward_progress_offtrack_mask: bool = True
    reward_launch_shaping_steps: int = 0
    reward_launch_speed_weight: float = 0.0
    reward_launch_brake_weight: float = 0.0
    reward_launch_speed_target_mps: float = 8.0
    reward_launch_brake_threshold: float = 0.3
    reward_launch_blocked_front_dist_m: float = 4.5
    reward_accumulate_offcourse_time: bool = False
    reward_accumulate_wall_time: bool = False
    reward_wall_contact_guard_m: float = 0.0
    reward_wall_speed_floor_mps: float = 0.0
    reward_steer_change_weight: float = 0.0
    reward_steer_history_weight: float = 0.0
    reward_steer_history_sharpness: float = 40.0
    reward_steer_history_offset: float = 0.10
    reward_steer_history_deadzone: float = 0.04
    reward_brake_steer_jitter_weight: float = 0.0
    reward_brake_steer_flip_weight: float = 0.0
    brake_steer_jitter_speed_kmh: float = 120.0
    brake_steer_jitter_brake: float = 0.25
    brake_steer_jitter_deadzone: float = 0.025
    reward_offtrack_mode: str = 'quad_kmh'
    reward_wall_mode: str = 'quad_kmh'
    reward_offtrack_linear_weight: float = 1.0
    reward_wall_linear_weight: float = 2.0
    reward_corner_overspeed_weight: float = 0.0
    reward_corner_overspeed_min_curvature: float = 0.005
    reward_corner_target_base_mps: float = 30.0
    reward_corner_target_curvature_gain: float = 450.0
    reward_corner_target_min_mps: float = 8.0
    reward_corner_target_max_mps: float = 30.0
    reward_near_wall_speed_weight: float = 0.0
    reward_near_wall_threshold_m: float = 2.0
    reward_near_wall_speed_floor_mps: float = 12.0
    reward_pitbox_penalty_weight: float = 0.0
    reward_pitbox_slot_radius_m: float = 8.0
    reward_pitbox_lateral_min_m: float = 1.2
    reward_pitbox_grace_steps: int = 20
    pit_ego_npc_rollout_steps: int = 0
    launch_release_enabled: bool = False
    launch_release_trigger_steps: int = 10
    launch_release_assist_steps: int = 8
    launch_release_movement_m: float = 0.5
    launch_release_speed_mps: float = 2.0
    launch_release_ego_throttle: float = 0.15
    launch_release_npc_throttle: float = 0.45
    reward_lap_complete_bonus: float = 0.0
    reward_finish_bonus: float = 0.0
    reward_reset_penalty: float = 12.0
    multicar_social_reward: bool = True
    multicar_overtake_logging: bool = True
    reset_penalty_on_stuck: bool = True
    rollout_deterministic: bool = False
    learner_car_idx: int = -1
    learner_car_indices: tuple = ()
    opponent_policy: str = 'frozen'
    opponent_speed_limit_kmh: float = 0.0
    opponent_speed_limit_margin_kmh: float = 8.0
    opponent_speed_limit_brake_gain: float = 0.35
    opponent_hide_behind_cars: bool = False
    realcar_reset_all_on_any_done: bool = False
    realcar_speed_tiers_enabled: bool = False
    realcar_speed_tiers_kmh: object = None
    realcar_speed_tiers_assign_mode: str = 'shuffle'
    realcar_speed_tier_margin_kmh: float = 8.0
    realcar_speed_tier_brake_gain: float = 0.35
    mc7_spawn_template: str = 'phase1'
    task_mode: str = ''
    static_obstacle_pass_margin_m: float = 5.0
    static_stabilization_steps: int = 10
    respawn_settle_steps: int = 2
    respawn_validate_sdf_m: float = 0.0
    respawn_max_speed_mps: float = 0.0
    respawn_max_yaw_error_deg: float = 0.0
    realcar_grid_ego_slot_mode: str = 'cycle'
    starting_grid_spawn_enabled: bool = False
    starting_grid_spawn_path: str = 'data/starting_grid_10_v183.json'
    pit_zone_spawn_enabled: bool = False
    pit_zone_spawn_path: str = 'data/pit_zone_spawn_10_v183.json'
    pit_zone_spawn_ratio: float = 0.0
    pit_zone_spawn_ego_only: bool = False
    pit_zone_ego_p1_prob: float = 0.0
    pit_zone_spawn_npc_pit_prob: float = 1.0
    pit_zone_spawn_per_car_prob: float = 0.0
    pit_zone_spawn_exclude_slots: str = ''
    starting_grid_random_track_ratio: float = 0.0
    scenario_groups_enabled: bool = False
    scenario_group_schedule: str = ''
    scenario_front_follow_spawn_min_m: float = 30.0
    scenario_front_follow_spawn_max_m: float = 100.0
    scenario_front_follow_speed_limit_kmh: float = 100.0
    scenario_slow_overtake_spawn_min_m: float = 20.0
    scenario_slow_overtake_spawn_max_m: float = 80.0
    scenario_slow_overtake_speed_limit_kmh: float = 70.0
    scenario_slow_overtake_normal_spawns_per_lap: int = 0
    scenario_slow_overtake_map_spread_enabled: bool = False
    scenario_slow_overtake_map_spread_bins: int = 24
    scenario_random_traffic_speed_tiers_kmh: object = None
    scenario_test_replica_speed_tiers_kmh: object = None
    scenario_random_traffic_active_npc_choices: object = None
    scenario_test_replica_active_npc_choices: object = None
    scenario_parked_npc_behind_m: float = 900.0
    interleaved_manual_transform_ports: bool = False
    front_npc_stuck_recycle_enabled: bool = False
    front_npc_stuck_recycle_steps: int = 10
    front_npc_stuck_recycle_dist_m: float = 2.0
    front_npc_stuck_recycle_cooldown_steps: int = 0
    front_npc_stuck_recycle_max_per_episode: int = 0
    static_npc_obstacle_enabled: bool = False
    static_npc_car_indices: object = None
    static_npc_spawn_min_m: float = 120.0
    static_npc_spawn_max_m: float = 240.0
    static_npc_reposition_margin_m: float = 8.0
    static_npc_reposition_too_close_m: float = 60.0
    static_npc_reposition_cooldown_steps: int = 15
    static_npc_target_clearance_m: float = 45.0
    static_npc_lateral_offsets_m: object = None
    static_npc_min_ego_speed_kmh: float = 0.0
    static_npc_min_episode_steps: int = 0
    static_npc_max_repositions_per_lap: int = 0
    static_npc_min_progress_gap_m: float = 0.0
    static_npc_pass_margin_m: float = 25.0
    static_npc_pass_bonus: float = 0.0
    static_npc_hold_behind_m: float = 900.0
    static_npc_send_manual_control: bool = False
    spawn_safety_sdf_m: float = 0.0
    spawn_sample_attempts: int = 32
    spawn_progress_blacklist = None
    spawn_progress_blacklist_width: float = 0.0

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
