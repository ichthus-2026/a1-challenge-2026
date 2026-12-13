from __future__ import annotations

from pathlib import Path

import yaml

from gtsophy_sac.config import GTSophyConfig


def infer_actor_structure(actor_state: dict) -> dict:
    if "ego_proj.0.weight" in actor_state and "ghost_encoder.phi.0.weight" in actor_state:
        trunk_indices = sorted(
            int(k.split(".")[1]) for k in actor_state
            if k.startswith("trunk.") and k.endswith(".weight")
        )
        if not trunk_indices:
            raise ValueError("unsupported DeepSets actor structure")
        ego_dim = int(actor_state["ego_proj.0.weight"].shape[1])
        ego_proj_dim = int(actor_state["ego_proj.0.weight"].shape[0])
        phi_keys = sorted(
            int(k.split(".")[2]) for k in actor_state
            if k.startswith("ghost_encoder.phi.") and k.endswith(".weight")
        )
        phi_hidden = int(actor_state[f"ghost_encoder.phi.{phi_keys[0]}.weight"].shape[0])
        slot_dim = int(actor_state[f"ghost_encoder.phi.{phi_keys[0]}.weight"].shape[1])
        ghost_proj_dim = int(actor_state["ghost_encoder.proj.weight"].shape[0])
        trunk_in = int(actor_state[f"trunk.{trunk_indices[0]}.weight"].shape[1])
        hidden_dim = int(actor_state[f"trunk.{trunk_indices[0]}.weight"].shape[0])
        is_temporal = any(k.startswith("gru.") for k in actor_state)
        ghost_dim = 14 * slot_dim if is_temporal else max(trunk_in - ego_proj_dim, 0)
        if ghost_dim <= 0:
            ghost_dim = 14 * slot_dim
        return {
            "obs_dim": ego_dim + ghost_dim,
            "hidden_dim": hidden_dim,
            "num_hidden_layers": len(trunk_indices),
            "social_branch_enabled": False,
            "social_base_obs_dim": 573,
            "social_obs_dim": max(ego_dim + ghost_dim - 573, 0),
            "social_hidden_dim": 256,
            "social_num_layers": 2,
            "actor_arch": "temporal_deepsets" if is_temporal else "deepsets",
            "deepsets_ego_proj_dim": ego_proj_dim,
            "deepsets_ghost_proj_dim": ghost_proj_dim,
            "deepsets_phi_hidden": phi_hidden,
            "deepsets_phi_layers": max(len(phi_keys), 1),
        }

    if any(k.startswith("base_trunk.") for k in actor_state):
        base_indices = sorted(
            int(k.split(".")[1]) for k in actor_state
            if k.startswith("base_trunk.") and k.endswith(".weight")
        )
        social_indices = sorted(
            int(k.split(".")[1]) for k in actor_state
            if k.startswith("social_trunk.") and k.endswith(".weight")
        )
        base_obs_dim = int(actor_state[f"base_trunk.{base_indices[0]}.weight"].shape[1])
        base_hidden_dim = int(actor_state[f"base_trunk.{base_indices[0]}.weight"].shape[0])
        social_obs_dim = int(actor_state[f"social_trunk.{social_indices[0]}.weight"].shape[1])
        social_hidden_dim = int(actor_state[f"social_trunk.{social_indices[0]}.weight"].shape[0])
        return {
            "obs_dim": base_obs_dim + social_obs_dim,
            "hidden_dim": base_hidden_dim,
            "num_hidden_layers": len(base_indices),
            "social_branch_enabled": True,
            "social_base_obs_dim": base_obs_dim,
            "social_obs_dim": social_obs_dim,
            "social_hidden_dim": social_hidden_dim,
            "social_num_layers": len(social_indices),
            "actor_arch": "mlp",
        }

    if any(k.startswith("base_net.") for k in actor_state):
        base_indices = sorted(
            int(k.split(".")[1]) for k in actor_state
            if k.startswith("base_net.") and k.endswith(".weight")
        )
        social_indices = sorted(
            int(k.split(".")[1]) for k in actor_state
            if k.startswith("social_net.") and k.endswith(".weight")
        )
        base_obs_dim = int(actor_state[f"base_net.{base_indices[0]}.weight"].shape[1])
        base_hidden_dim = int(actor_state[f"base_net.{base_indices[0]}.weight"].shape[0])
        social_obs_dim = int(actor_state[f"social_net.{social_indices[0]}.weight"].shape[1])
        social_hidden_dim = int(actor_state[f"social_net.{social_indices[0]}.weight"].shape[0])
        return {
            "obs_dim": base_obs_dim + social_obs_dim,
            "hidden_dim": base_hidden_dim,
            "num_hidden_layers": len(base_indices),
            "social_branch_enabled": True,
            "social_base_obs_dim": base_obs_dim,
            "social_obs_dim": social_obs_dim,
            "social_hidden_dim": social_hidden_dim,
            "social_num_layers": len(social_indices),
            "actor_arch": "mlp",
        }

    trunk_indices = sorted(
        int(k.split(".")[1]) for k in actor_state
        if k.startswith("trunk.") and k.endswith(".weight")
    )
    if not trunk_indices:
        raise ValueError("unsupported actor structure")
    obs_dim = int(actor_state[f"trunk.{trunk_indices[0]}.weight"].shape[1])
    hidden_dim = int(actor_state[f"trunk.{trunk_indices[0]}.weight"].shape[0])
    return {
        "obs_dim": obs_dim,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": len(trunk_indices),
        "social_branch_enabled": False,
        "social_base_obs_dim": 573,
        "social_obs_dim": max(obs_dim - 573, 0),
        "social_hidden_dim": 256,
        "social_num_layers": 2,
        "actor_arch": "mlp",
    }


def build_config(ckpt: dict) -> GTSophyConfig:
    snapshot = dict(ckpt.get("config_snapshot", {}) or {})
    actor_info = infer_actor_structure(ckpt["actor"])
    steer_only = bool(snapshot.get("steer_only", False))
    action_dim = 1 if steer_only else int(snapshot.get("action_dim", 2))

    has_gru_keys = any(k.startswith("gru.") for k in ckpt["actor"].keys())
    actor_arch = str(snapshot.get("actor_arch", actor_info.get("actor_arch", "mlp")))
    use_gru = bool(snapshot.get(
        "use_gru", has_gru_keys or actor_arch == "temporal_deepsets"))
    gru_hidden_dim = int(snapshot.get("gru_hidden_dim", 256))
    if use_gru and has_gru_keys:
        hh = ckpt["actor"].get("gru.weight_hh_l0")
        if hh is not None:
            gru_hidden_dim = hh.shape[1]

    default_obs_dim = actor_info["obs_dim"]
    if use_gru and actor_arch != "temporal_deepsets":
        wi = ckpt["actor"].get("gru.weight_ih_l0")
        if wi is not None:
            default_obs_dim = wi.shape[1]

    return GTSophyConfig(
        obs_dim=int(snapshot.get("obs_dim", default_obs_dim)),
        action_dim=action_dim,
        hidden_dim=int(snapshot.get("hidden_dim", actor_info["hidden_dim"])),
        num_hidden_layers=int(snapshot.get("num_hidden_layers", actor_info["num_hidden_layers"])),
        critic_layernorm=bool(snapshot.get("critic_layernorm", False)),
        actor_dropout=float(snapshot.get("actor_dropout", 0.0)),
        use_gru=use_gru,
        gru_hidden_dim=gru_hidden_dim,
        gru_obs_projection_dim=int(snapshot.get("gru_obs_projection_dim", 0)),
        critic_use_gru=bool(snapshot.get("critic_use_gru", False)),
        critic_gru_hidden_dim=int(snapshot.get(
            "critic_gru_hidden_dim", gru_hidden_dim)),
        social_branch_enabled=bool(snapshot.get("social_branch_enabled", actor_info["social_branch_enabled"])),
        social_base_obs_dim=int(snapshot.get("social_base_obs_dim", actor_info["social_base_obs_dim"])),
        social_obs_dim=int(snapshot.get("social_obs_dim", actor_info["social_obs_dim"])),
        social_hidden_dim=int(snapshot.get("social_hidden_dim", actor_info["social_hidden_dim"])),
        social_num_layers=int(snapshot.get("social_num_layers", actor_info["social_num_layers"])),
        actor_arch=actor_arch,
        deepsets_ego_proj_dim=int(snapshot.get(
            "deepsets_ego_proj_dim", actor_info.get("deepsets_ego_proj_dim", 1024))),
        deepsets_ghost_proj_dim=int(snapshot.get(
            "deepsets_ghost_proj_dim", actor_info.get("deepsets_ghost_proj_dim", 1024))),
        deepsets_phi_hidden=int(snapshot.get(
            "deepsets_phi_hidden", actor_info.get("deepsets_phi_hidden", 256))),
        deepsets_phi_layers=int(snapshot.get(
            "deepsets_phi_layers", actor_info.get("deepsets_phi_layers", 2))),
        sim_fps=int(snapshot.get("sim_fps", 10) or 10),
        max_steps=int(snapshot.get("max_steps", 0) or 0),
        steer_only=steer_only,
        use_delta_steer=True,
        free_steer=False,
        delta_steer_scale=float(snapshot.get("delta_steer_scale", 0.12) or 0.12),
        delta_accel_scale=float(snapshot.get("delta_accel_scale", 0.05) or 0.05),
        max_delta_steer=float(snapshot.get("max_delta_steer", 0.028) or 0.028),
        terminate_on_collision=bool(snapshot.get("terminate_on_collision", False)),
        terminate_on_off_track=bool(snapshot.get("terminate_on_off_track", True)),
        terminate_on_wall_contact=bool(snapshot.get("terminate_on_wall_contact", False)),
        terminate_on_impact=bool(snapshot.get("terminate_on_impact", False)),
        terminate_on_hard_out_of_bounds=bool(snapshot.get("terminate_on_hard_out_of_bounds", False)),
        off_track_jam_steps=int(snapshot.get("off_track_jam_steps", 0) or 0),
        wall_contact_jam_steps=int(snapshot.get("wall_contact_jam_steps", 0) or 0),
        stuck_speed_kmh=float(snapshot.get("stuck_speed_kmh", 0.0) or 0.0),
        stuck_steps=int(snapshot.get("stuck_steps", 0) or 0),
        pos_stuck_dist=float(snapshot.get("pos_stuck_dist", 2.0) or 2.0),
        pos_stuck_steps=int(snapshot.get("pos_stuck_steps", 30) or 30),
        no_progress_steps=int(snapshot.get("no_progress_steps", 0) or 0),
        no_progress_threshold_m=float(snapshot.get("no_progress_threshold_m", 2.0) or 2.0),
        scenario_reset_on_any_done=bool(snapshot.get("scenario_reset_on_any_done", False)),
        teleport_reset_on_done=bool(snapshot.get("teleport_reset_on_done", True)),
    )


def apply_training_yaml(config: GTSophyConfig, yaml_path: Path | None) -> None:
    if yaml_path is None:
        return
    data = yaml.safe_load(yaml_path.read_text()) or {}
    passthrough_prefixes = (
        "ghost_",
        "npc_",
        "learner_",
        "raw_action_delay_",
        "slip_estimator",
        "multighost_",
    )
    passthrough_keys = {
        "learner_car_idx",
        "opponent_policy",
        "teleport_reset_on_done",
        "teleport_reset_all_on_learner_done",
        "scenario_reset_on_any_done",
        "n_ghosts_per_env_max",
        "spawn_sampler",
        "spawn_strategy",
        "manual_spawn_path",
        "fixed_step_steer_interp",
    }
    applied = []
    for key, value in data.items():
        if (
            hasattr(config, key)
            or key.startswith(passthrough_prefixes)
            or key in passthrough_keys
        ):
            setattr(config, key, value)
            applied.append(key)
    print(f"[Config] applied {len(applied)} keys from {yaml_path}", flush=True)
