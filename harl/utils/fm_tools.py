"""Utilities for Flow Matching data collection in MAMuJoCo."""

import numpy as np
import torch


_SUPPORTED_BODY_STATE_DIMS = {
    "Ant": 6,
    "Hopper": 5,
    "HalfCheetah": 5,
    "Walker2d": 5,
    "Humanoid": 8,
}

_FGS_SPECS = {
    "Ant": {
        "forward_velocity_index": 3,
        "smoothness_indices": (3, 4, 5),
    },
    "Hopper": {
        "forward_velocity_index": 2,
        "smoothness_indices": (2, 3, 4),
    },
    "HalfCheetah": {
        "forward_velocity_index": 2,
        "smoothness_indices": (2, 3, 4),
    },
    "Walker2d": {
        "forward_velocity_index": 2,
        "smoothness_indices": (2, 3, 4),
    },
    "Humanoid": {
        "forward_velocity_index": 4,
        "smoothness_indices": (4, 5, 6, 7),
    },
}


def canonical_mamujoco_env_name(env_name):
    """Map a scenario name such as ``Ant-v2`` to a supported robot name."""
    if env_name is None:
        raise NotImplementedError(
            "Flow Matching body_state extraction not implemented for this env."
        )

    if env_name in _SUPPORTED_BODY_STATE_DIMS:
        return env_name
    if env_name.startswith("Ant-"):
        return "Ant"
    if env_name.startswith("Hopper-"):
        return "Hopper"
    if env_name in ["HalfCheetah-v2", "half_cheetah"] or env_name.startswith(
        "HalfCheetah-"
    ):
        return "HalfCheetah"
    if env_name.startswith("Walker2d-"):
        return "Walker2d"
    if env_name in ["Humanoid-v2", "HumanoidStandup-v2"] or env_name.startswith(
        "Humanoid-"
    ):
        return "Humanoid"

    raise NotImplementedError(
        "Flow Matching body_state extraction not implemented for this env."
    )


def get_body_state_dim(env_name):
    """Return the supported body-state dimension for a MAMuJoCo task."""
    return _SUPPORTED_BODY_STATE_DIMS[canonical_mamujoco_env_name(env_name)]


def get_fgs_specs(env_name):
    """Return the body-state indices used by the FGS metric."""
    return _FGS_SPECS[canonical_mamujoco_env_name(env_name)]


def build_horizon_loss_weights(
    horizon,
    use_horizon_loss_weight=False,
    horizon_weight_type="linear",
    horizon_weight_min=0.05,
    device=None,
    dtype=torch.float32,
):
    """Build shared horizon weights for FM and auxiliary value losses."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")

    if horizon == 1 or not use_horizon_loss_weight:
        return torch.ones((horizon,), device=device, dtype=dtype)

    if horizon_weight_type != "linear":
        raise NotImplementedError(
            f"Unsupported horizon_weight_type: {horizon_weight_type}."
        )

    return torch.linspace(
        1.0,
        float(horizon_weight_min),
        steps=horizon,
        device=device,
        dtype=dtype,
    )


def _select_body_state_source(obs, share_obs, min_last_index):
    """Prefer centralized observations, then fall back to local observations."""
    if share_obs is not None and share_obs.shape[-1] > min_last_index:
        return share_obs
    if obs is not None and obs.shape[-1] > min_last_index:
        return obs
    raise ValueError(
        "Body-state extraction requires share_obs or obs to contain the required indices."
    )


def _quat_to_euler(quat):
    """Convert Mujoco free-joint quaternion [qw, qx, qy, qz] to roll/pitch/yaw.

    Mujoco stores free-joint orientation in ``qpos`` as
    ``[x, y, z, qw, qx, qy, qz]``. Ant's `_get_obs()` drops the first two root
    position entries and therefore exposes ``qpos[3:7]`` as the torso
    quaternion, not Euler angles.
    """
    qw = quat[..., 0]
    qx = quat[..., 1]
    qy = quat[..., 2]
    qz = quat[..., 3]

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def extract_body_state(obs, share_obs, env_name):
    """Extract robot trunk state from a MAMuJoCo observation layout.

    The extractor assumes the underlying raw Mujoco observation layout:
    - Ant:    [qpos[2:], qvel, cfrc_ext]
    - Hopper: [qpos[1:], qvel]

    HARL's runtime ``share_obs`` is normalized in ``MujocoMulti.get_state()``, so
    the environment calls this helper on the raw ``env._get_obs()`` vector. The
    function still keeps the requested fallback order: prefer ``share_obs`` first,
    then ``obs``.
    """
    env_name = canonical_mamujoco_env_name(env_name)

    if env_name == "Ant":
        source = _select_body_state_source(obs, share_obs, min_last_index=18)

        # Ant raw state layout follows gym AntEnv/_get_obs and
        # manyagent_ant._get_obs: [qpos[2:], qvel, cfrc_ext].
        # source[..., 0]      -> qpos[2]    -> torso height
        # source[..., 1:5]    -> qpos[3:7]  -> torso quaternion [qw, qx, qy, qz]
        # source[..., 13]     -> qvel[0]    -> root x velocity (torso vx)
        # source[..., 14]     -> qvel[1]    -> root y velocity (torso vy)
        # source[..., 18]     -> qvel[5]    -> root angular velocity around z
        #                                        (torso yaw rate)
        torso_height = source[..., 0]
        torso_roll, torso_pitch, _ = _quat_to_euler(source[..., 1:5])
        torso_vx = source[..., 13]
        torso_vy = source[..., 14]
        torso_yaw_rate = source[..., 18]

        return np.stack(
            (
                torso_height,
                torso_roll,
                torso_pitch,
                torso_vx,
                torso_vy,
                torso_yaw_rate,
            ),
            axis=-1,
        ).astype(np.float32)

    if env_name == "Hopper":
        source = _select_body_state_source(obs, share_obs, min_last_index=7)

        # Hopper raw state layout follows gym HopperEnv/_get_obs:
        # [qpos[1:], qvel].
        # source[..., 0]      -> qpos[1]    -> torso height
        # source[..., 1]      -> qpos[2]    -> torso angle
        # source[..., 5]      -> qvel[0]    -> root x velocity (torso vx)
        # source[..., 6]      -> qvel[1]    -> root z velocity (torso vz)
        # source[..., 7]      -> qvel[2]    -> root pitch angular velocity
        torso_height = source[..., 0]
        torso_angle = source[..., 1]
        torso_vx = source[..., 5]
        torso_vz = source[..., 6]
        torso_angular_velocity = source[..., 7]

        return np.stack(
            (
                torso_height,
                torso_angle,
                torso_vx,
                torso_vz,
                torso_angular_velocity,
            ),
            axis=-1,
        ).astype(np.float32)

    if env_name == "HalfCheetah":
        source = _select_body_state_source(obs, share_obs, min_last_index=10)

        # HalfCheetah raw state layout follows gym HalfCheetahEnv/_get_obs:
        # [qpos[1:], qvel].
        # source[..., 0]      -> qpos[1]    -> torso height
        # source[..., 1]      -> qpos[2]    -> torso pitch angle
        # source[..., 8]      -> qvel[0]    -> root x velocity (torso vx)
        # source[..., 9]      -> qvel[1]    -> root z velocity (torso vz)
        # source[..., 10]     -> qvel[2]    -> torso pitch angular velocity
        torso_height = source[..., 0]
        torso_angle = source[..., 1]
        torso_vx = source[..., 8]
        torso_vz = source[..., 9]
        torso_angular_velocity = source[..., 10]

        return np.stack(
            (
                torso_height,
                torso_angle,
                torso_vx,
                torso_vz,
                torso_angular_velocity,
            ),
            axis=-1,
        ).astype(np.float32)

    if env_name == "Walker2d":
        source = _select_body_state_source(obs, share_obs, min_last_index=10)

        # Walker2d raw state layout follows gym Walker2dEnv/_get_obs:
        # [qpos[1:], clip(qvel, -10, 10)].
        # source[..., 0]      -> qpos[1]    -> torso height
        # source[..., 1]      -> qpos[2]    -> torso pitch angle
        # source[..., 8]      -> qvel[0]    -> root x velocity (torso vx)
        # source[..., 9]      -> qvel[1]    -> root z velocity (torso vz)
        # source[..., 10]     -> qvel[2]    -> torso pitch angular velocity
        torso_height = source[..., 0]
        torso_angle = source[..., 1]
        torso_vx = source[..., 8]
        torso_vz = source[..., 9]
        torso_angular_velocity = source[..., 10]

        return np.stack(
            (
                torso_height,
                torso_angle,
                torso_vx,
                torso_vz,
                torso_angular_velocity,
            ),
            axis=-1,
        ).astype(np.float32)

    if env_name == "Humanoid":
        source = _select_body_state_source(obs, share_obs, min_last_index=27)

        # Humanoid raw state layout follows gym HumanoidEnv/_get_obs:
        # [qpos[2:], qvel, cinert, cvel, qfrc_actuator, cfrc_ext].
        # source[..., 0]      -> qpos[2]    -> torso height
        # source[..., 1:5]    -> qpos[3:7]  -> torso quaternion [qw, qx, qy, qz]
        # source[..., 22]     -> qvel[0]    -> root x velocity (torso vx)
        # source[..., 23]     -> qvel[1]    -> root y velocity (torso vy)
        # source[..., 24]     -> qvel[2]    -> root z velocity (torso vz)
        # source[..., 27]     -> qvel[5]    -> root angular velocity around z
        #                                        (torso yaw rate)
        torso_height = source[..., 0]
        torso_roll, torso_pitch, torso_yaw = _quat_to_euler(source[..., 1:5])
        torso_vx = source[..., 22]
        torso_vy = source[..., 23]
        torso_vz = source[..., 24]
        torso_yaw_rate = source[..., 27]

        return np.stack(
            (
                torso_height,
                torso_roll,
                torso_pitch,
                torso_yaw,
                torso_vx,
                torso_vy,
                torso_vz,
                torso_yaw_rate,
            ),
            axis=-1,
        ).astype(np.float32)

    raise NotImplementedError(
        "Flow Matching body_state extraction not implemented for this env."
    )


def build_flow_matching_samples(
    body_states,
    action_all,
    dones,
    history_len,
    horizon,
    use_multi_horizon=False,
    use_fm_target_normalization=False,
    fm_target_norm_std_floor=1e-3,
):
    """Build FM samples while respecting rollout boundaries."""
    if history_len <= 0:
        raise ValueError(f"history_len must be positive, got {history_len}.")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")

    if body_states.ndim != 3:
        raise ValueError(
            f"Expected body_states with shape [T+1, N, D], got {body_states.shape}."
        )
    if action_all.ndim != 3:
        raise ValueError(
            f"Expected action_all with shape [T, N, A], got {action_all.shape}."
        )

    dones = np.asarray(dones)
    if dones.ndim == 3 and dones.shape[-1] == 1:
        dones = np.squeeze(dones, axis=-1)
    if dones.ndim != 2:
        raise ValueError(f"Expected dones with shape [T, N], got {dones.shape}.")

    total_steps, n_rollout_threads, body_state_dim = body_states.shape
    episode_length, action_threads, total_action_dim = action_all.shape
    if total_steps != episode_length + 1:
        raise ValueError(
            "body_states must have exactly one more time step than action_all/dones."
        )
    if action_threads != n_rollout_threads or dones.shape != (
        episode_length,
        n_rollout_threads,
    ):
        raise ValueError("action_all and dones must align with body_states.")

    body_history_batch = []
    action_all_batch = []
    target_seq_batch = []
    valid_horizon_mask_batch = []

    min_t = history_len - 1
    max_t = episode_length - horizon

    for thread_id in range(n_rollout_threads):
        for t in range(min_t, max_t + 1):
            transition_start = t - history_len + 1
            transition_end = t + horizon

            if np.any(dones[transition_start:transition_end, thread_id]):
                continue

            # The current state index is t, so the history window is
            # [t - history_len + 1, ..., t] with exactly `history_len` states.
            body_history_batch.append(body_states[transition_start : t + 1, thread_id].copy())
            action_all_batch.append(action_all[t, thread_id].copy())
            if use_multi_horizon:
                # First version keeps only samples whose full H-step horizon is valid.
                # This means t + horizon is in-bounds and no done occurs in [t, t + horizon).
                target_seq = [
                    body_states[t + h + 1, thread_id] - body_states[t, thread_id]
                    for h in range(horizon)
                ]
                target_seq = np.stack(target_seq, axis=0)
                target_seq_batch.append(target_seq.copy())
                valid_horizon_mask_batch.append(
                    np.ones((horizon,), dtype=np.float32)
                )
            else:
                target_seq = (
                    body_states[t + horizon, thread_id] - body_states[t, thread_id]
                )
                target_seq_batch.append(target_seq[None, ...].copy())

    if not body_history_batch:
        target_horizon = horizon if use_multi_horizon else 1
        empty = {
            "body_history": np.zeros(
                (0, history_len, body_state_dim), dtype=np.float32
            ),
            "body_state_mean": np.zeros((body_state_dim,), dtype=np.float32),
            "body_state_std": np.ones((body_state_dim,), dtype=np.float32),
            "action_all": np.zeros((0, total_action_dim), dtype=np.float32),
            # ``target_velocity`` is not a physical velocity. It is the FM path
            # velocity target, i.e. a body-state delta target.
            "z1": np.zeros(
                (0, target_horizon * body_state_dim), dtype=np.float32
            ),
            "target_seq": np.zeros(
                (0, target_horizon, body_state_dim), dtype=np.float32
            ),
            "target_mean": np.zeros((target_horizon, body_state_dim), dtype=np.float32),
            "target_std": np.full(
                (target_horizon, body_state_dim),
                fm_target_norm_std_floor,
                dtype=np.float32,
            ),
            "use_fm_target_normalization": bool(use_fm_target_normalization),
            "fm_target_norm_std_floor": float(fm_target_norm_std_floor),
        }
        if use_fm_target_normalization:
            empty["body_history_norm"] = np.zeros(
                (0, history_len, body_state_dim), dtype=np.float32
            )
            empty["body_history_norm_mean"] = 0.0
            empty["body_history_norm_std"] = 1.0
            empty["z1_norm"] = np.zeros(
                (0, target_horizon * body_state_dim), dtype=np.float32
            )
            empty["target_seq_norm"] = np.zeros(
                (0, target_horizon, body_state_dim), dtype=np.float32
            )
            empty["target_seq_norm_mean"] = 0.0
            empty["target_seq_norm_std"] = 1.0
        if use_multi_horizon:
            empty["valid_horizon_mask"] = np.zeros((0, horizon), dtype=np.float32)
        return empty

    body_history = np.stack(body_history_batch).astype(np.float32)
    body_history_info = normalize_fm_body_history(
        body_history,
        use_fm_target_normalization=use_fm_target_normalization,
        fm_target_norm_std_floor=fm_target_norm_std_floor,
    )
    target_seq = np.stack(target_seq_batch).astype(np.float32)
    target_info = normalize_fm_targets(
        target_seq,
        use_fm_target_normalization=use_fm_target_normalization,
        fm_target_norm_std_floor=fm_target_norm_std_floor,
    )

    samples = {
        "body_history": body_history_info["body_history"],
        "body_state_mean": body_history_info["body_state_mean"],
        "body_state_std": body_history_info["body_state_std"],
        "action_all": np.stack(action_all_batch).astype(np.float32),
        # ``target_velocity`` is a path-velocity target in the FM formulation.
        # It is the flattened body-state delta target.
        "z1": target_info["target_velocity_original"],
        "target_seq": target_info["target_seq_original"],
        "target_mean": target_info["target_mean"],
        "target_std": target_info["target_std"],
        "use_fm_target_normalization": bool(use_fm_target_normalization),
        "fm_target_norm_std_floor": float(fm_target_norm_std_floor),
    }
    if use_fm_target_normalization:
        samples["body_history_norm"] = body_history_info["body_history_norm"]
        samples["body_history_norm_mean"] = body_history_info["body_history_norm_mean"]
        samples["body_history_norm_std"] = body_history_info["body_history_norm_std"]
        samples["z1_norm"] = target_info["target_velocity_norm"]
        samples["target_seq_norm"] = target_info["target_seq_norm"]
        samples["target_seq_norm_mean"] = target_info["target_seq_norm_mean"]
        samples["target_seq_norm_std"] = target_info["target_seq_norm_std"]
    if use_multi_horizon:
        samples["target_seq"] = np.stack(target_seq_batch).astype(np.float32)
        samples["valid_horizon_mask"] = np.stack(valid_horizon_mask_batch).astype(
            np.float32
        )
    return samples


def build_fm_samples(*args, **kwargs):
    """Backward-compatible alias for on-policy FM sample construction."""
    return build_flow_matching_samples(*args, **kwargs)


def normalize_fm_body_history(
    body_history_original,
    use_fm_target_normalization=False,
    fm_target_norm_std_floor=1e-3,
):
    """Normalize FM body-history inputs over batch and time dimensions."""
    body_history_original = np.asarray(body_history_original, dtype=np.float32)
    if body_history_original.ndim != 3:
        raise ValueError(
            "body_history_original must have shape [batch, history_len, body_state_dim]."
        )

    body_state_mean = np.mean(body_history_original, axis=(0, 1)).astype(np.float32)
    body_state_std = np.std(body_history_original, axis=(0, 1), ddof=0).astype(
        np.float32
    )
    body_state_std = np.maximum(
        body_state_std, np.float32(fm_target_norm_std_floor)
    ).astype(np.float32)

    info = {
        "body_history": body_history_original,
        "body_state_mean": body_state_mean,
        "body_state_std": body_state_std,
        "use_fm_target_normalization": bool(use_fm_target_normalization),
        "fm_target_norm_std_floor": float(fm_target_norm_std_floor),
    }
    if not use_fm_target_normalization:
        return info

    body_history_norm = (
        (body_history_original - body_state_mean[None, None, :])
        / body_state_std[None, None, :]
    ).astype(np.float32)
    info.update(
        {
            "body_history_norm": body_history_norm,
            "body_history_norm_mean": float(body_history_norm.mean()),
            "body_history_norm_std": float(body_history_norm.std(ddof=0)),
        }
    )
    return info


def normalize_fm_targets(
    target_seq_original,
    use_fm_target_normalization=False,
    fm_target_norm_std_floor=1e-3,
):
    """Normalize FM body-state delta targets over the whole sample set.

    ``target_seq_original`` is the unflattened FM path-velocity target with shape
    [batch, horizon, body_state_dim]. It is a body-state delta target, not a
    physical velocity target.
    """
    target_seq_original = np.asarray(target_seq_original, dtype=np.float32)
    if target_seq_original.ndim != 3:
        raise ValueError(
            "target_seq_original must have shape [batch, horizon, body_state_dim]."
        )

    target_mean = np.mean(target_seq_original, axis=0).astype(np.float32)
    target_std = np.std(target_seq_original, axis=0, ddof=0).astype(np.float32)
    target_std = np.maximum(
        target_std, np.float32(fm_target_norm_std_floor)
    ).astype(np.float32)
    target_velocity_original = target_seq_original.reshape(
        target_seq_original.shape[0], -1
    ).astype(np.float32)

    info = {
        "target_seq_original": target_seq_original,
        "target_velocity_original": target_velocity_original,
        "target_mean": target_mean,
        "target_std": target_std,
        "use_fm_target_normalization": bool(use_fm_target_normalization),
        "fm_target_norm_std_floor": float(fm_target_norm_std_floor),
    }
    if not use_fm_target_normalization:
        return info

    target_seq_norm = ((target_seq_original - target_mean) / target_std).astype(
        np.float32
    )
    info.update(
        {
            "target_seq_norm": target_seq_norm,
            "target_velocity_norm": target_seq_norm.reshape(
                target_seq_norm.shape[0], -1
            ).astype(np.float32),
            "target_seq_norm_mean": float(target_seq_norm.mean()),
            "target_seq_norm_std": float(target_seq_norm.std(ddof=0)),
        }
    )
    return info


def normalize_body_history_with_stats(body_history, body_state_mean, body_state_std):
    """Normalize FM body-history tensors/arrays with precomputed statistics."""
    if torch.is_tensor(body_history):
        return (body_history - body_state_mean.unsqueeze(0).unsqueeze(0)) / (
            body_state_std.unsqueeze(0).unsqueeze(0)
        )
    return (body_history - body_state_mean[None, None, :]) / (
        body_state_std[None, None, :]
    )


def denormalize_fm_predictions(pred_seq_norm, target_mean, target_std):
    """Denormalize FM path-velocity predictions back to original target scale."""
    return pred_seq_norm * target_std + target_mean


def build_aux_value_targets(rewards, dones, value_preds, horizon, gamma, value_normalizer=None):
    """Build n-step auxiliary value targets with per-horizon masks."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")

    rewards = np.asarray(rewards, dtype=np.float32)
    value_preds = np.asarray(value_preds, dtype=np.float32)
    dones = _normalize_done_flags(dones)

    if rewards.ndim >= 3 and rewards.shape[-1] == 1:
        rewards = rewards[..., 0]
    if value_preds.ndim >= 3 and value_preds.shape[-1] == 1:
        value_preds = value_preds[..., 0]

    if rewards.ndim == 2:
        flat_rewards = rewards
        flat_value_preds = value_preds
        flat_dones = dones
    elif rewards.ndim == 3:
        flat_rewards = rewards.reshape(rewards.shape[0], -1)
        flat_value_preds = value_preds.reshape(value_preds.shape[0], -1)
        flat_dones = np.repeat(dones[:, :, None], rewards.shape[2], axis=2).reshape(
            rewards.shape[0], -1
        )
    else:
        raise ValueError(
            f"Unsupported rewards shape for aux targets: {rewards.shape}."
        )

    if flat_value_preds.shape[0] != flat_rewards.shape[0] + 1:
        raise ValueError(
            "value_preds must have one more timestep than rewards for aux targets."
        )

    episode_length, batch_size = flat_rewards.shape
    aux_targets = np.zeros((episode_length, batch_size, horizon), dtype=np.float32)
    valid_mask = np.zeros_like(aux_targets)

    if value_normalizer is not None:
        bootstrap_value_preds = value_normalizer.denormalize(flat_value_preds)
    else:
        bootstrap_value_preds = flat_value_preds

    for t in range(episode_length):
        for h_idx in range(horizon):
            n_step = h_idx + 1
            end_t = t + n_step
            if end_t > episode_length:
                continue

            reward_window = flat_rewards[t:end_t]
            done_window = flat_dones[t:end_t]
            valid = ~np.any(done_window, axis=0)
            if not np.any(valid):
                continue

            discounted = np.zeros((batch_size,), dtype=np.float32)
            for l in range(n_step):
                discounted += (gamma**l) * flat_rewards[t + l]
            target = discounted + (gamma**n_step) * bootstrap_value_preds[end_t]
            aux_targets[t, valid, h_idx] = target[valid]
            valid_mask[t, valid, h_idx] = 1.0

    if value_normalizer is not None:
        aux_targets = (
            value_normalizer.normalize(aux_targets.reshape(-1, 1))
            .cpu()
            .numpy()
            .reshape(episode_length, batch_size, horizon)
        )

    return {
        "aux_value_targets": aux_targets.astype(np.float32),
        "aux_valid_mask": valid_mask.astype(np.float32),
        "valid_aux_target_ratio": float(valid_mask.mean()) if valid_mask.size > 0 else 0.0,
    }


def compute_aux_value_loss(
    aux_values,
    aux_target_batch,
    aux_valid_mask_batch,
    value_normalizer=None,
    use_horizon_loss_weight=False,
    horizon_weight_type="linear",
    horizon_weight_min=0.05,
):
    """Compute masked auxiliary horizon value loss for centralized V critics.

    ``aux_target_batch`` should already be on the same scale as ``aux_values``.
    When a ``ValueNorm`` is used, the buffer-side target builder is responsible
    for applying the normalization once before this loss is computed.
    """

    aux_error = aux_values - aux_target_batch
    aux_valid_mask_batch = aux_valid_mask_batch.to(aux_error.dtype)
    if use_horizon_loss_weight and aux_error.shape[-1] > 1:
        horizon_weights = build_horizon_loss_weights(
            aux_error.shape[-1],
            use_horizon_loss_weight=True,
            horizon_weight_type=horizon_weight_type,
            horizon_weight_min=horizon_weight_min,
            device=aux_error.device,
            dtype=aux_error.dtype,
        ).view(1, -1)
        weighted_mask = aux_valid_mask_batch * horizon_weights
        aux_loss = ((aux_error**2) * weighted_mask).sum() / (
            weighted_mask.sum() + 1e-8
        )
    else:
        valid_count = aux_valid_mask_batch.sum().clamp(min=1.0)
        aux_loss = ((aux_error**2) * aux_valid_mask_batch).sum() / valid_count
    valid_ratio = float(aux_valid_mask_batch.mean().item())
    return aux_loss, valid_ratio


def _normalize_fgs_rewards(rewards):
    """Convert EP/FP rollout rewards to [T, N] for logging metrics."""
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.ndim == 4 and rewards.shape[-1] == 1:
        return np.mean(rewards[..., 0], axis=2)
    if rewards.ndim == 3 and rewards.shape[-1] == 1:
        return rewards[..., 0]
    if rewards.ndim == 2:
        return rewards
    raise ValueError(f"Unsupported rewards shape for FGS: {rewards.shape}.")


def _normalize_done_flags(dones):
    """Convert done flags to [T, N]."""
    dones = np.asarray(dones)
    if dones.ndim == 3 and dones.shape[-1] == 1:
        dones = np.squeeze(dones, axis=-1)
    if dones.ndim != 2:
        raise ValueError(f"Expected dones with shape [T, N], got {dones.shape}.")
    return dones


def _prepare_fgs_segment_inputs(body_states, dones, env_name):
    """Validate and normalize inputs shared by FGS segment utilities."""
    env_name = canonical_mamujoco_env_name(env_name)
    specs = get_fgs_specs(env_name)

    body_states = np.asarray(body_states, dtype=np.float32)
    if body_states.ndim != 3:
        raise ValueError(
            f"Expected body_states with shape [T+1, N, D], got {body_states.shape}."
        )

    dones = _normalize_done_flags(dones)
    total_states, n_rollout_threads, _ = body_states.shape
    if dones.shape != (total_states - 1, n_rollout_threads):
        raise ValueError(
            "dones must have one fewer timestep than body_states for FGS metrics."
        )

    smoothness_indices = np.array(specs["smoothness_indices"], dtype=np.int64)
    return specs, body_states, dones, total_states, n_rollout_threads, smoothness_indices


def _compute_segment_start_indices(done_flags, total_states):
    """Return the causal episode-segment start index for each body-state step."""
    segment_starts = np.zeros((total_states,), dtype=np.int64)
    segment_start = 0
    for state_index in range(1, total_states):
        if done_flags[state_index - 1]:
            segment_start = state_index
        segment_starts[state_index] = segment_start
    return segment_starts


def _compute_segment_fgs_components(
    segment_states, forward_velocity_index, smoothness_indices
):
    """Compute forward/stability/smoothness for one contiguous segment."""
    if segment_states.shape[0] == 0:
        return np.zeros(3, dtype=np.float32)

    reference_body_state = segment_states[0]
    transition_states = segment_states[:-1]
    velocity_states = segment_states[:, smoothness_indices]

    if transition_states.shape[0] > 0:
        forward_progress = float(
            np.sum(transition_states[:, forward_velocity_index], dtype=np.float64)
        )
    else:
        forward_progress = 0.0

    stability_penalty = float(
        np.sum((segment_states - reference_body_state) ** 2, dtype=np.float64)
    )

    if velocity_states.shape[0] >= 2:
        velocity_deltas = np.diff(velocity_states, axis=0)
        smoothness_numerator = np.sum(velocity_deltas ** 2, dtype=np.float64)
        smoothness_denominator = np.sum(
            velocity_states[:-1] ** 2, dtype=np.float64
        ) + 1e-8
        smoothness = float(smoothness_numerator / smoothness_denominator)
    else:
        smoothness = 0.0

    return np.array(
        (forward_progress, stability_penalty, smoothness), dtype=np.float32
    )


def build_fgs_feature_trajectories(body_states, dones, env_name):
    """Build per-state causal FGS component trajectories for logging."""
    (
        specs,
        body_states,
        dones,
        total_states,
        n_rollout_threads,
        smoothness_indices,
    ) = _prepare_fgs_segment_inputs(body_states, dones, env_name)
    fgs_features = np.zeros((total_states, n_rollout_threads, 3), dtype=np.float32)

    for thread_id in range(n_rollout_threads):
        segment_starts = _compute_segment_start_indices(
            dones[:, thread_id], total_states
        )
        for state_index, segment_start in enumerate(segment_starts):
            segment_states = body_states[segment_start : state_index + 1, thread_id]
            fgs_features[state_index, thread_id] = _compute_segment_fgs_components(
                segment_states,
                specs["forward_velocity_index"],
                smoothness_indices,
            )

    return fgs_features


def compute_fgs_metrics(body_states, rewards, dones, env_name, alpha, beta, gamma=1.0):
    """Compute rollout-level FM Guidance Score statistics.

    FGS uses the stored body-state trajectories to measure:
    - forward progress via forward trunk velocity accumulation;
    - stability via squared deviation from the first body-state in each segment;
    - smoothness via normalized velocity-change energy.

    The rollout may contain multiple episodes per thread. Metrics are computed on
    each contiguous segment separated by ``done`` and then averaged.
    """
    env_name = canonical_mamujoco_env_name(env_name)

    body_states = np.asarray(body_states, dtype=np.float32)
    if body_states.ndim != 3:
        raise ValueError(
            f"Expected body_states with shape [T+1, N, D], got {body_states.shape}."
        )

    reward_steps = _normalize_fgs_rewards(rewards)
    dones = _normalize_done_flags(dones)

    if body_states.shape[0] != reward_steps.shape[0] + 1:
        raise ValueError(
            "body_states must have exactly one more time step than rewards/dones."
        )
    if reward_steps.shape != dones.shape:
        raise ValueError("rewards and dones must align for FGS computation.")

    fgs_features = build_fgs_feature_trajectories(body_states, dones, env_name)
    forward_progress_values = []
    stability_penalty_values = []
    smoothness_values = []
    episode_reward_values = []

    total_steps, n_rollout_threads = reward_steps.shape

    for thread_id in range(n_rollout_threads):
        segment_start = 0
        for step in range(total_steps):
            if dones[step, thread_id]:
                forward_progress, stability_penalty, smoothness = fgs_features[
                    step, thread_id
                ]
                forward_progress_values.append(float(forward_progress))
                stability_penalty_values.append(float(stability_penalty))
                smoothness_values.append(float(smoothness))
                episode_reward_values.append(
                    float(
                        np.sum(
                            reward_steps[segment_start : step + 1, thread_id],
                            dtype=np.float64,
                        )
                    )
                )
                segment_start = step + 1
        if segment_start < total_steps:
            forward_progress, stability_penalty, smoothness = fgs_features[
                total_steps, thread_id
            ]
            forward_progress_values.append(float(forward_progress))
            stability_penalty_values.append(float(stability_penalty))
            smoothness_values.append(float(smoothness))
            episode_reward_values.append(
                float(
                    np.sum(reward_steps[segment_start:, thread_id], dtype=np.float64)
                )
            )

    if not forward_progress_values:
        return {
            "fgs_score": 0.0,
            "fgs_forward_progress": 0.0,
            "fgs_stability_penalty": 0.0,
            "fgs_smoothness": 0.0,
            "fgs_alpha": float(alpha),
            "fgs_beta": float(beta),
            "fgs_gamma": float(gamma),
            "fgs_num_segments": 0.0,
            "fgs_average_episode_reward": 0.0,
        }

    forward_progress_avg = float(np.mean(forward_progress_values))
    stability_penalty_avg = float(np.mean(stability_penalty_values))
    smoothness_avg = float(np.mean(smoothness_values))
    fgs_score = float(
        alpha * forward_progress_avg
        - beta * stability_penalty_avg
        - gamma * smoothness_avg
    )

    return {
        "fgs_score": fgs_score,
        "fgs_forward_progress": forward_progress_avg,
        "fgs_stability_penalty": stability_penalty_avg,
        "fgs_smoothness": smoothness_avg,
        "fgs_alpha": float(alpha),
        "fgs_beta": float(beta),
        "fgs_gamma": float(gamma),
        "fgs_num_segments": float(len(forward_progress_values)),
        "fgs_average_episode_reward": float(np.mean(episode_reward_values)),
    }
