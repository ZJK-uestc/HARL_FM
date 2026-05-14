"""Flow Matching auxiliary manager for on-policy centralized V critics."""

import os
import numpy as np
import torch

from harl.algorithms.fm.body_flow_trainer import BodyFlowTrainer
from harl.models.flow_matching import BodyFlowModel
from harl.utils.envs_tools import get_shape_from_act_space
from harl.utils.fm_tools import (
    build_horizon_loss_weights,
    build_aux_value_targets,
    compute_aux_value_loss,
    compute_fgs_metrics,
    denormalize_fm_predictions,
    get_body_state_dim,
    normalize_body_history_with_stats,
)


class FMManager:
    """Own Flow Matching configuration, training, diagnostics, and critic features.

    This manager only targets on-policy algorithms that use rollout buffers and a
    centralized V critic. Off-policy / replay-buffer / Q-critic integration is
    intentionally out of scope.
    """

    def __init__(
        self,
        args,
        algo_args,
        env_args,
        obs_space,
        share_obs_space,
        act_space,
        state_type,
        num_agents,
        device,
    ):
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self.obs_space = obs_space
        self.share_obs_space = share_obs_space
        self.act_space = act_space
        self.state_type = state_type
        self.num_agents = num_agents
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.use_fm = env_args.get("use_fm", False)
        self.use_multi_horizon_fm = env_args.get("use_multi_horizon_fm", False)
        self.multi_horizon_fm_steps = env_args.get("multi_horizon_fm_steps", 10)
        # Keep the public config name ``train_fm`` but avoid colliding with the
        # ``train_fm(...)`` method below.
        self.train_fm_enabled = env_args.get("train_fm", False)
        self.use_fm_critic = env_args.get("use_fm_critic", False)
        self.freeze_fm_for_critic = env_args.get("freeze_fm_for_critic", True)
        self.fm_critic_detach = env_args.get("fm_critic_detach", True)
        self.use_aux_value_heads = env_args.get("use_aux_value_heads", False)
        self.aux_value_loss_coef = env_args.get("aux_value_loss_coef", 0.1)
        self.aux_value_gamma = env_args.get("aux_value_gamma", 0.99)
        self.use_horizon_loss_weight = env_args.get("use_horizon_loss_weight", False)
        self.horizon_weight_type = env_args.get("horizon_weight_type", "linear")
        self.horizon_weight_min = env_args.get("horizon_weight_min", 0.05)
        self.fm_sequence_embed_dim = env_args.get("fm_sequence_embed_dim", 64)
        self.fm_sequence_encoder_type = env_args.get(
            "fm_sequence_encoder_type", "mlp"
        )
        self.fm_debug = env_args.get("fm_debug", False)
        self.fm_grad_debug = env_args.get("fm_grad_debug", False)
        self.fm_grad_debug_interval_episodes = env_args.get(
            "fm_grad_debug_interval_episodes", 50
        )
        self.fm_update_interval = env_args.get("fm_update_interval", 5)
        self.fm_stop_relative_error = env_args.get("fm_stop_relative_error", 0.05)
        self.fm_resume_relative_error = env_args.get(
            "fm_resume_relative_error",
            max(self.fm_stop_relative_error, 0.06),
        )
        self.fm_feature_scale = env_args.get("fm_feature_scale", 1.0)
        self.use_fm_target_normalization = env_args.get(
            "use_fm_target_normalization", False
        )
        self.fm_target_norm_std_floor = env_args.get(
            "fm_target_norm_std_floor", 1e-3
        )
        self.fgs_alpha = env_args.get("fgs_alpha", 1.0)
        self.fgs_beta = env_args.get("fgs_beta", 0.1)
        self.fgs_gamma = env_args.get("fgs_gamma", 100.0)
        self.fm_history_len = env_args.get("fm_history_len", 5)
        self.fm_horizon = env_args.get("fm_horizon", 5)
        self.fm_env_name = env_args.get("scenario", args["env"])

        if self.fm_update_interval < 1:
            raise ValueError("fm_update_interval must be >= 1.")
        if self.fm_grad_debug_interval_episodes < 1:
            raise ValueError("fm_grad_debug_interval_episodes must be >= 1.")
        if not 0.0 <= self.horizon_weight_min <= 1.0:
            raise ValueError("horizon_weight_min must be in [0, 1].")

        self.fm_body_state_dim = None
        self.fm_action_dims = None
        self.fm_total_action_dim = None
        self.fm_feature_dim = None
        self.fm_model = None
        self.fm_trainer = None
        self.critic = None
        self.original_critic_obs_dim = None
        self.updates_paused = False
        self.last_monitor_error = None
        self.debug_printed = False
        self.latest_info = {}
        self.latest_status = ""
        self.has_fm_normalizer = False
        self.body_state_mean = None
        self.body_state_std = None
        self.target_mean = None
        self.target_std = None
        self.body_history_norm_mean = 0.0
        self.body_history_norm_std = 1.0
        self.target_seq_norm_mean = 0.0
        self.target_seq_norm_std = 1.0

        if self.use_fm:
            if args["env"] != "mamujoco":
                raise NotImplementedError(
                    "Flow Matching rollout data collection is only implemented for supported MAMuJoCo environments."
                )
            self.fm_body_state_dim = get_body_state_dim(self.fm_env_name)
            self.fm_action_dims = [
                get_shape_from_act_space(action_space) for action_space in act_space
            ]
            self.fm_total_action_dim = sum(self.fm_action_dims)
            self.fm_feature_dim = (
                self.multi_horizon_fm_steps * self.fm_body_state_dim
                if self.use_multi_horizon_fm
                else self.fm_body_state_dim
            )
            self.env_args["fm_body_state_dim"] = self.fm_body_state_dim
            self.env_args["fm_feature_dim"] = self.fm_feature_dim
            self.env_args["multi_horizon_fm_steps"] = self.multi_horizon_fm_steps
            self._reset_normalization_cache()
        elif self.train_fm_enabled:
            raise ValueError("train_fm=True requires use_fm=True.")
        elif self.use_fm_critic:
            raise ValueError("use_fm_critic=True requires use_fm=True.")

        if self.use_fm and (self.train_fm_enabled or self.use_fm_critic):
            self.fm_model = BodyFlowModel(
                {
                    "fm_body_state_dim": self.fm_body_state_dim,
                    "fm_history_len": self.fm_history_len,
                    "fm_total_action_dim": self.fm_total_action_dim,
                    "fm_hidden_dim": self.env_args.get("fm_hidden_dim", 128),
                    "fm_history_embed_dim": self.env_args.get(
                        "fm_history_embed_dim", 64
                    ),
                    "fm_action_embed_dim": self.env_args.get(
                        "fm_action_embed_dim", 64
                    ),
                    "fm_use_gru": self.env_args.get("fm_use_gru", False),
                    "fm_output_dim": self.fm_feature_dim,
                    "activation_func": self.algo_args["model"].get(
                        "activation_func", "relu"
                    ),
                }
            ).to(self.device)
            if self.train_fm_enabled:
                self.fm_trainer = BodyFlowTrainer(
                    {
                        "fm_lr": self.env_args.get("fm_lr", 1e-3),
                        "fm_train_epochs": self.env_args.get("fm_train_epochs", 1),
                        "fm_batch_size": self.env_args.get("fm_batch_size", 256),
                        "use_multi_horizon_fm": self.use_multi_horizon_fm,
                        "multi_horizon_fm_steps": self.multi_horizon_fm_steps,
                        "use_fm_target_normalization": self.use_fm_target_normalization,
                        "fm_target_norm_std_floor": self.fm_target_norm_std_floor,
                        "use_horizon_loss_weight": self.use_horizon_loss_weight,
                        "horizon_weight_type": self.horizon_weight_type,
                        "horizon_weight_min": self.horizon_weight_min,
                    },
                    self.fm_model,
                    device=self.device,
                )

    def enabled(self):
        """Whether Flow Matching is enabled at all."""
        return self.use_fm

    def attach_critic(self, critic, original_critic_obs_dim):
        """Attach the centralized V critic for shared diagnostics."""
        self.critic = critic
        self.original_critic_obs_dim = original_critic_obs_dim
        if critic is not None:
            critic.fm_manager = self

    def configure_critic_args(self, critic_args, original_critic_obs_dim):
        """Inject FM-related centralized-V-critic arguments."""
        updated = dict(critic_args)
        updated.update(
            {
                "aux_value_loss_coef": self.aux_value_loss_coef,
                "use_fm_critic": self.use_fm_critic,
                "use_multi_horizon_fm": self.use_multi_horizon_fm,
                "use_aux_value_heads": self.use_aux_value_heads,
                "original_critic_obs_dim": original_critic_obs_dim,
                "fm_feature_dim": self.fm_feature_dim,
                "fm_sequence_embed_dim": self.fm_sequence_embed_dim,
                "fm_sequence_encoder_type": self.fm_sequence_encoder_type,
                "aux_horizon": self.multi_horizon_fm_steps,
                "use_horizon_loss_weight": self.use_horizon_loss_weight,
                "horizon_weight_type": self.horizon_weight_type,
                "horizon_weight_min": self.horizon_weight_min,
            }
        )
        return updated

    def configure_buffer_args(self, buffer_args):
        """Inject FM / auxiliary-head arguments into on-policy critic buffers."""
        updated = dict(buffer_args)
        updated.update(
            {
                "use_fm": self.use_fm,
                "use_fm_critic": self.use_fm_critic,
                "use_multi_horizon_fm": self.use_multi_horizon_fm,
                "use_aux_value_heads": self.use_aux_value_heads,
                "use_fm_target_normalization": self.use_fm_target_normalization,
                "fm_target_norm_std_floor": self.fm_target_norm_std_floor,
                "fm_history_len": self.fm_history_len,
                "fm_horizon": self.fm_horizon,
                "multi_horizon_fm_steps": self.multi_horizon_fm_steps,
                "fm_body_state_dim": self.fm_body_state_dim,
                "fm_total_action_dim": self.fm_total_action_dim,
                "fm_feature_dim": self.fm_feature_dim,
                "aux_value_gamma": self.aux_value_gamma,
                "aux_horizon": self.multi_horizon_fm_steps,
                "use_horizon_loss_weight": self.use_horizon_loss_weight,
                "horizon_weight_type": self.horizon_weight_type,
                "horizon_weight_min": self.horizon_weight_min,
            }
        )
        return updated

    def get_horizon_loss_weights(self, horizon, dtype=torch.float32, device=None):
        """Return the shared FM/critic horizon-loss weights for a given horizon."""
        return build_horizon_loss_weights(
            horizon,
            use_horizon_loss_weight=self.use_horizon_loss_weight,
            horizon_weight_type=self.horizon_weight_type,
            horizon_weight_min=self.horizon_weight_min,
            device=self.device if device is None else device,
            dtype=dtype,
        )

    def _build_horizon_weight_info(self, horizon):
        """Return scalar/debug info for the configured horizon weights."""
        horizon_weights = (
            self.get_horizon_loss_weights(horizon).detach().cpu().numpy().astype(np.float32)
        )
        return {
            "use_horizon_loss_weight": bool(self.use_horizon_loss_weight),
            "horizon_weight_type": self.horizon_weight_type,
            "horizon_weight_min": float(self.horizon_weight_min),
            "horizon_weights": horizon_weights,
            "horizon_weights_min": float(horizon_weights.min()),
            "horizon_weights_max": float(horizon_weights.max()),
            "horizon_weights_mean": float(horizon_weights.mean()),
        }

    def _get_target_horizon(self):
        """Return the FM prediction horizon used by the model output."""
        return self.multi_horizon_fm_steps if self.use_multi_horizon_fm else 1

    def _reset_normalization_cache(self):
        """Initialize rollout-time FM normalization with identity statistics."""
        if not self.use_fm:
            return
        target_horizon = self._get_target_horizon()
        self.body_state_mean = torch.zeros((self.fm_body_state_dim,), **self.tpdv)
        self.body_state_std = torch.ones((self.fm_body_state_dim,), **self.tpdv)
        self.target_mean = torch.zeros(
            (target_horizon, self.fm_body_state_dim), **self.tpdv
        )
        self.target_std = torch.ones(
            (target_horizon, self.fm_body_state_dim), **self.tpdv
        )
        self.body_history_norm_mean = 0.0
        self.body_history_norm_std = 1.0
        self.target_seq_norm_mean = 0.0
        self.target_seq_norm_std = 1.0
        self.has_fm_normalizer = False

    def _update_normalization_cache_from_samples(self, fm_samples):
        """Cache FM normalization stats from the latest rollout samples."""
        if not self.use_fm or fm_samples is None:
            return
        if int(fm_samples["z1"].shape[0]) <= 0:
            return
        self.body_state_mean = torch.as_tensor(
            fm_samples["body_state_mean"], **self.tpdv
        )
        self.body_state_std = torch.as_tensor(
            fm_samples["body_state_std"], **self.tpdv
        )
        self.target_mean = torch.as_tensor(fm_samples["target_mean"], **self.tpdv)
        self.target_std = torch.as_tensor(fm_samples["target_std"], **self.tpdv)
        self.body_history_norm_mean = float(
            fm_samples.get("body_history_norm_mean", 0.0)
        )
        self.body_history_norm_std = float(
            fm_samples.get("body_history_norm_std", 1.0)
        )
        self.target_seq_norm_mean = float(fm_samples.get("target_seq_norm_mean", 0.0))
        self.target_seq_norm_std = float(fm_samples.get("target_seq_norm_std", 1.0))
        self.has_fm_normalizer = True

    def _get_normalizer_checkpoint(self):
        """Serialize the latest FM normalization state for checkpointing."""
        return {
            "has_fm_normalizer": bool(self.has_fm_normalizer),
            "body_state_mean": self.body_state_mean.detach().cpu(),
            "body_state_std": self.body_state_std.detach().cpu(),
            "target_mean": self.target_mean.detach().cpu(),
            "target_std": self.target_std.detach().cpu(),
            "body_history_norm_mean": float(self.body_history_norm_mean),
            "body_history_norm_std": float(self.body_history_norm_std),
            "target_seq_norm_mean": float(self.target_seq_norm_mean),
            "target_seq_norm_std": float(self.target_seq_norm_std),
        }

    def _restore_normalizer_checkpoint(self, normalizer_state):
        """Restore cached FM normalization statistics from a checkpoint dict."""
        if not self.use_fm or normalizer_state is None:
            return
        self.body_state_mean = torch.as_tensor(
            normalizer_state["body_state_mean"], **self.tpdv
        )
        self.body_state_std = torch.as_tensor(
            normalizer_state["body_state_std"], **self.tpdv
        )
        self.target_mean = torch.as_tensor(
            normalizer_state["target_mean"], **self.tpdv
        )
        self.target_std = torch.as_tensor(normalizer_state["target_std"], **self.tpdv)
        self.body_history_norm_mean = float(
            normalizer_state.get("body_history_norm_mean", 0.0)
        )
        self.body_history_norm_std = float(
            normalizer_state.get("body_history_norm_std", 1.0)
        )
        self.target_seq_norm_mean = float(
            normalizer_state.get("target_seq_norm_mean", 0.0)
        )
        self.target_seq_norm_std = float(
            normalizer_state.get("target_seq_norm_std", 1.0)
        )
        self.has_fm_normalizer = bool(
            normalizer_state.get("has_fm_normalizer", True)
        )

    def get_zero_fm_feature(self, batch_size):
        """Return a zero FM auxiliary feature with the requested batch size."""
        if not self.use_fm_critic:
            raise RuntimeError("get_zero_fm_feature requires use_fm_critic=True.")
        return np.zeros((batch_size, self.fm_feature_dim), dtype=np.float32)

    def build_critic_input(self, share_obs, fm_feature):
        """Concatenate detached FM features onto centralized critic inputs."""
        if fm_feature is None:
            return share_obs.copy().astype(np.float32)
        if self.state_type == "EP":
            return np.concatenate((share_obs, fm_feature), axis=-1).astype(np.float32)
        fm_feature_expanded = np.repeat(
            fm_feature[:, None, :], self.num_agents, axis=1
        )
        return np.concatenate((share_obs, fm_feature_expanded), axis=-1).astype(
            np.float32
        )

    def build_zero_aux_critic_input(self, share_obs):
        """Append zero FM features while preserving the original critic obs."""
        if not self.use_fm_critic:
            return share_obs.copy().astype(np.float32)
        return self.build_critic_input(
            share_obs, self.get_zero_fm_feature(share_obs.shape[0])
        )

    def build_body_history(self, critic_buffer, state_index):
        """Build the latest FM body-state history for each rollout thread."""
        if not self.use_fm:
            raise RuntimeError("build_body_history requires use_fm=True.")
        available_history = critic_buffer.body_states[: state_index + 1]
        if available_history.shape[0] >= self.fm_history_len:
            history = available_history[-self.fm_history_len :]
        else:
            pad = np.repeat(
                available_history[0:1],
                self.fm_history_len - available_history.shape[0],
                axis=0,
            )
            history = np.concatenate((pad, available_history), axis=0)
        return np.transpose(history, (1, 0, 2)).astype(np.float32)

    def flatten_joint_actions(self, actions):
        """Flatten per-agent continuous actions into the FM joint-action vector."""
        if not self.use_fm:
            raise RuntimeError("flatten_joint_actions requires use_fm=True.")
        return np.concatenate(
            [
                actions[:, agent_id, : action_dim]
                for agent_id, action_dim in enumerate(self.fm_action_dims)
            ],
            axis=-1,
        ).astype(np.float32)

    @torch.no_grad()
    def build_critic_features(
        self,
        share_obs,
        body_history,
        action_all,
        detach_fm=True,
        return_debug=False,
    ):
        """Build detached FM critic features from the FM model.

        The FM model predicts a path-velocity target, i.e. a body-state delta
        target rather than a physical velocity. When target normalization is
        enabled, rollout inference reuses the cached training-set statistics:
        body-history inputs are normalized before the FM forward pass, and the FM
        prediction is denormalized back to the original delta scale before it is
        exposed to the critic.
        """
        if not self.use_fm_critic:
            if return_debug:
                return {"fm_feature": None, "critic_input": share_obs.copy()}
            return None
        if self.fm_model is None:
            raise RuntimeError("FM model is not initialized.")
        if action_all.ndim == 3:
            action_all = self.flatten_joint_actions(action_all)

        horizon = self._get_target_horizon()
        z_tau = torch.zeros(
            (body_history.shape[0], self.fm_feature_dim),
            device=self.device,
            dtype=torch.float32,
        )
        tau = torch.zeros(
            (body_history.shape[0], 1),
            device=self.device,
            dtype=torch.float32,
        )
        body_history_t = torch.as_tensor(body_history, **self.tpdv)
        action_all_t = torch.as_tensor(action_all, **self.tpdv)
        body_history_model_input = body_history_t
        if self.use_fm_target_normalization:
            body_history_model_input = normalize_body_history_with_stats(
                body_history_t,
                self.body_state_mean,
                self.body_state_std,
            )
        pred_velocity_model = self.fm_model(
            z_tau, tau, body_history_model_input, action_all_t
        )
        pred_velocity_critic = pred_velocity_model
        pred_velocity_norm = None
        if self.use_fm_target_normalization:
            pred_velocity_norm = pred_velocity_model
            pred_seq_norm = pred_velocity_model.reshape(
                -1, horizon, self.fm_body_state_dim
            )
            pred_seq_original = denormalize_fm_predictions(
                pred_seq_norm,
                self.target_mean,
                self.target_std,
            )
            pred_velocity_critic = pred_seq_original.reshape(
                pred_seq_original.shape[0], -1
            )
        if detach_fm or self.fm_critic_detach:
            pred_velocity_critic = pred_velocity_critic.detach()
            if pred_velocity_norm is not None:
                pred_velocity_norm = pred_velocity_norm.detach()
        pred_velocity_critic = pred_velocity_critic * self.fm_feature_scale
        fm_feature = pred_velocity_critic.cpu().numpy().astype(np.float32)
        critic_input = self.build_critic_input(share_obs, fm_feature)
        if return_debug:
            return {
                "fm_feature": fm_feature,
                "critic_input": critic_input,
                "pred_velocity": fm_feature,
                "pred_velocity_norm": (
                    pred_velocity_norm.cpu().numpy().astype(np.float32)
                    if pred_velocity_norm is not None
                    else None
                ),
                "body_history_model_input": body_history_model_input.cpu()
                .numpy()
                .astype(np.float32),
            }
        return fm_feature

    def build_samples(self, rollout_buffer, env_info=None):
        """Build FM rollout samples from the on-policy critic buffer."""
        if not self.use_fm:
            return None
        fm_samples = rollout_buffer.build_flow_matching_samples()
        self._update_normalization_cache_from_samples(fm_samples)
        return fm_samples

    def _default_train_info(self, fm_samples):
        """Create a default FM logging dict for skipped/no-op updates."""
        if fm_samples is None:
            return {}
        horizon = (
            int(fm_samples["target_seq"].shape[1])
            if "target_seq" in fm_samples
            else (self.multi_horizon_fm_steps if self.use_multi_horizon_fm else 1)
        )
        return {
            "fm_loss": 0.0,
            "multi_horizon_fm_loss": 0.0,
            "fm_monitor_error": (
                float(self.last_monitor_error)
                if self.last_monitor_error is not None
                else 0.0
            ),
            "per_dim_relative_error_mean": 0.0,
            "per_horizon_relative_error": None,
            "per_dim_relative_error": None,
            "use_fm_target_normalization": bool(
                fm_samples.get(
                    "use_fm_target_normalization",
                    self.use_fm_target_normalization,
                )
            ),
            "fm_target_norm_std_floor": float(
                fm_samples.get(
                    "fm_target_norm_std_floor", self.fm_target_norm_std_floor
                )
            ),
            "body_state_mean": fm_samples.get("body_state_mean"),
            "body_state_std": fm_samples.get("body_state_std"),
            "target_mean": fm_samples.get("target_mean"),
            "target_std": fm_samples.get("target_std"),
            "body_history_norm_mean": fm_samples.get("body_history_norm_mean"),
            "body_history_norm_std": fm_samples.get("body_history_norm_std"),
            "target_seq_norm_mean": fm_samples.get("target_seq_norm_mean"),
            "target_seq_norm_std": fm_samples.get("target_seq_norm_std"),
            "num_samples": int(fm_samples["z1"].shape[0]),
            "num_updates": 0,
            "pred_velocity": None,
            "pred_velocity_seq": None,
            "target_velocity": None,
            "target_seq": None,
            "valid_horizon_mask": None,
            "z_tau": None,
            "body_history": None,
            "action_all": None,
            "fm_update_triggered": 0.0,
            "fm_update_paused": float(self.updates_paused),
            "fm_update_interval": float(self.fm_update_interval),
            "fm_feature_scale": float(self.fm_feature_scale),
            "multi_horizon_steps": float(self.multi_horizon_fm_steps),
            "fm_skipped_by_interval": 0.0,
            "fm_skipped_by_threshold": 0.0,
            "fm_eval_only": 0.0,
            "fm_status": "training disabled" if not self.train_fm_enabled else "",
            "critic_fm_feature_space": (
                "original_after_denormalization"
                if fm_samples.get(
                    "use_fm_target_normalization",
                    self.use_fm_target_normalization,
                )
                else "original"
            ),
            **self._build_horizon_weight_info(horizon),
        }

    def train_fm(self, fm_samples, episode):
        """Train FM with stop/resume hysteresis on rollout samples."""
        if not self.use_fm or fm_samples is None:
            self.latest_info = {}
            self.latest_status = ""
            return None

        self._update_normalization_cache_from_samples(fm_samples)
        fm_train_info = self._default_train_info(fm_samples)

        if not self.train_fm_enabled:
            self.latest_info = fm_train_info
            self.latest_status = fm_train_info.get("fm_status", "")
            return fm_train_info

        if fm_train_info["num_samples"] == 0:
            fm_train_info["fm_status"] = "no FM samples in current rollout"
            self.latest_info = fm_train_info
            self.latest_status = fm_train_info["fm_status"]
            return fm_train_info

        if episode % self.fm_update_interval != 0:
            fm_train_info["fm_skipped_by_interval"] = 1.0
            fm_train_info["fm_status"] = (
                "skipped by fm_update_interval={}".format(self.fm_update_interval)
            )
            self.latest_info = fm_train_info
            self.latest_status = fm_train_info["fm_status"]
            return fm_train_info

        if self.updates_paused:
            eval_info = self.fm_trainer.evaluate(fm_samples)
            fm_train_info.update(eval_info)
            fm_train_info["fm_eval_only"] = 1.0
            self.last_monitor_error = fm_train_info["fm_monitor_error"]
            if fm_train_info["fm_monitor_error"] <= self.fm_resume_relative_error:
                fm_train_info["fm_skipped_by_threshold"] = 1.0
                fm_train_info["fm_status"] = (
                    "kept paused: fm_monitor_error={} <= fm_resume_relative_error={}".format(
                        fm_train_info["fm_monitor_error"],
                        self.fm_resume_relative_error,
                    )
                )
                self.latest_info = fm_train_info
                self.latest_status = fm_train_info["fm_status"]
                return fm_train_info

            self.updates_paused = False
            fm_train_info["fm_status"] = (
                "resumed: fm_monitor_error={} > fm_resume_relative_error={}".format(
                    fm_train_info["fm_monitor_error"],
                    self.fm_resume_relative_error,
                )
            )

        train_info = self.fm_trainer.train(fm_samples)
        fm_train_info.update(train_info)
        fm_train_info["fm_update_triggered"] = 1.0
        self.last_monitor_error = fm_train_info["fm_monitor_error"]
        if fm_train_info["fm_monitor_error"] < self.fm_stop_relative_error:
            self.updates_paused = True
            fm_train_info["fm_status"] = (
                "updated and paused: fm_monitor_error={} < fm_stop_relative_error={}".format(
                    fm_train_info["fm_monitor_error"], self.fm_stop_relative_error
                )
            )
        else:
            fm_train_info["fm_status"] = "updated"

        fm_train_info["fm_update_paused"] = float(self.updates_paused)
        self.latest_info = fm_train_info
        self.latest_status = fm_train_info["fm_status"]
        return fm_train_info

    def summarize_fm_info(self, fm_train_info=None):
        """Return scalar FM metrics suitable for generic logger/critic summaries."""
        info = self.latest_info if fm_train_info is None else fm_train_info
        if not info:
            return {}
        return {
            "fm_loss": float(info.get("fm_loss", 0.0)),
            "multi_horizon_fm_loss": float(info.get("multi_horizon_fm_loss", 0.0)),
            "fm_monitor_error": float(info.get("fm_monitor_error", 0.0)),
            "per_dim_relative_error_mean": float(
                info.get("per_dim_relative_error_mean", 0.0)
            ),
            "fm_num_samples": float(info.get("num_samples", 0)),
            "fm_num_updates": float(info.get("num_updates", 0)),
            "fm_update_triggered": float(info.get("fm_update_triggered", 0.0)),
            "fm_update_paused": float(info.get("fm_update_paused", 0.0)),
            "fm_skipped_by_interval": float(info.get("fm_skipped_by_interval", 0.0)),
            "fm_skipped_by_threshold": float(
                info.get("fm_skipped_by_threshold", 0.0)
            ),
            "fm_eval_only": float(info.get("fm_eval_only", 0.0)),
            "fm_update_interval": float(self.fm_update_interval),
            "fm_feature_scale": float(self.fm_feature_scale),
            "multi_horizon_steps": float(self.multi_horizon_fm_steps),
            "fm_stop_relative_error": float(self.fm_stop_relative_error),
            "fm_resume_relative_error": float(self.fm_resume_relative_error),
            "use_fm_target_normalization": float(
                1.0 if info.get("use_fm_target_normalization", False) else 0.0
            ),
            "fm_paused": float(1.0 if self.updates_paused else 0.0),
        }

    def tensorboard_scalars(self, prefix="fm", fm_info=None):
        """Return unified FM tensorboard scalars."""
        info = self.latest_info if fm_info is None else fm_info
        if not info:
            return {}
        scalars = {
            f"{prefix}/fm_loss": float(info.get("fm_loss", 0.0)),
            f"{prefix}/fm_monitor_error": float(info.get("fm_monitor_error", 0.0)),
            f"{prefix}/per_dim_relative_error_mean": float(
                info.get("per_dim_relative_error_mean", 0.0)
            ),
            f"{prefix}/multi_horizon_steps": float(self.multi_horizon_fm_steps),
            f"{prefix}/use_target_normalization": float(
                1.0 if info.get("use_fm_target_normalization", False) else 0.0
            ),
            f"{prefix}/fm_paused": float(1.0 if self.updates_paused else 0.0),
            f"{prefix}/use_horizon_loss_weight": float(
                1.0 if info.get("use_horizon_loss_weight", False) else 0.0
            ),
            f"{prefix}/horizon_weight_min": float(
                info.get("horizon_weight_min", self.horizon_weight_min)
            ),
            f"{prefix}/horizon_weights_min": float(
                info.get("horizon_weights_min", 1.0)
            ),
            f"{prefix}/horizon_weights_max": float(
                info.get("horizon_weights_max", 1.0)
            ),
            f"{prefix}/horizon_weights_mean": float(
                info.get("horizon_weights_mean", 1.0)
            ),
        }
        per_horizon_relative_error = info.get("per_horizon_relative_error")
        if per_horizon_relative_error is not None:
            for horizon_id, value in enumerate(per_horizon_relative_error):
                scalars[f"{prefix}/per_horizon_relative_error_h{horizon_id}"] = float(
                    value
                )
        per_dim_relative_error = info.get("per_dim_relative_error")
        if per_dim_relative_error is not None:
            for dim_id, value in enumerate(per_dim_relative_error):
                scalars[f"{prefix}/per_dim_relative_error_dim{dim_id}"] = float(value)
        return scalars

    def log(self, logger, prefix="fm"):
        """Write unified FM tensorboard metrics via the shared HARL logger."""
        if not self.use_fm or not self.latest_info:
            return
        for tag, value in self.tensorboard_scalars(prefix=prefix).items():
            logger.writter.add_scalars(tag, {tag: value}, logger.total_num_steps)
        if hasattr(logger.writter, "add_text"):
            logger.writter.add_text(
                f"{prefix}/horizon_weight_type",
                str(self.latest_info.get("horizon_weight_type", self.horizon_weight_type)),
                logger.total_num_steps,
            )

    def get_fm_info(self):
        """Return the latest FM training/eval summary."""
        return self.latest_info

    def compute_fgs(self, critic_buffer):
        """Compute rollout-level FM guidance metrics."""
        if not self.use_fm:
            return {}
        fgs_info = compute_fgs_metrics(
            critic_buffer.body_states,
            critic_buffer.rewards,
            critic_buffer.dones,
            self.fm_env_name,
            self.fgs_alpha,
            self.fgs_beta,
            self.fgs_gamma,
        )
        if self.fm_debug:
            print("FGS debug score:", fgs_info["fgs_score"])
            print(
                "FGS debug forward_progress:",
                fgs_info["fgs_forward_progress"],
            )
            print(
                "FGS debug stability_penalty:",
                fgs_info["fgs_stability_penalty"],
            )
            print("FGS debug smoothness:", fgs_info["fgs_smoothness"])
            print("FGS debug num_segments:", int(fgs_info["fgs_num_segments"]))
        return fgs_info

    def build_aux_value_targets(self, rollout_buffer, value_normalizer=None):
        """Build auxiliary n-step targets for centralized V-critic heads."""
        if not self.use_aux_value_heads:
            return {
                "aux_value_targets": None,
                "aux_valid_mask": None,
                "valid_aux_target_ratio": 0.0,
            }
        return build_aux_value_targets(
            rollout_buffer.rewards,
            rollout_buffer.dones,
            rollout_buffer.value_preds,
            self.multi_horizon_fm_steps,
            self.aux_value_gamma,
            value_normalizer=value_normalizer,
        )

    def compute_aux_value_loss(
        self, aux_values, aux_targets, aux_masks, value_normalizer=None
    ):
        """Compute auxiliary value-head loss without touching the FM model."""
        return compute_aux_value_loss(
            aux_values,
            aux_targets,
            aux_masks,
            value_normalizer=value_normalizer,
            use_horizon_loss_weight=self.use_horizon_loss_weight,
            horizon_weight_type=self.horizon_weight_type,
            horizon_weight_min=self.horizon_weight_min,
        )

    def prep_rollout(self):
        """Put the FM model in eval mode for rollout-time feature generation."""
        if self.fm_model is not None:
            self.fm_model.eval()

    def prep_training(self):
        """Put the FM model in train mode before optimization."""
        if self.fm_model is not None:
            self.fm_model.train()

    def save(self, save_dir):
        """Save FM model state through the FM trainer when available."""
        if self.fm_trainer is not None:
            self.fm_trainer.save(save_dir)
        elif self.fm_model is not None:
            torch.save(
                self.fm_model.state_dict(), str(save_dir) + "/body_flow_model.pt"
            )
        if self.use_fm:
            torch.save(
                self._get_normalizer_checkpoint(),
                str(save_dir) + "/body_flow_normalizer.pt",
            )

    def restore(self, model_dir):
        """Restore FM model/trainer state when checkpoint files exist."""
        fm_model_path = str(model_dir) + "/body_flow_model.pt"
        fm_normalizer_path = str(model_dir) + "/body_flow_normalizer.pt"
        if self.fm_trainer is not None and os.path.exists(fm_model_path):
            self.fm_trainer.restore(model_dir)
        elif self.fm_model is not None and os.path.exists(fm_model_path):
            self.fm_model.load_state_dict(
                torch.load(fm_model_path, map_location=self.device)
            )
        if self.use_fm and os.path.exists(fm_normalizer_path):
            self._restore_normalizer_checkpoint(
                torch.load(fm_normalizer_path, map_location=self.device)
            )

    def maybe_debug(
        self,
        critic_buffer,
        body_state_debug_info,
        current_share_obs=None,
        fm_train_info=None,
    ):
        """Print one-shot FM manager diagnostics when ``fm_debug`` is enabled."""
        if not self.use_fm or not self.fm_debug or self.debug_printed:
            return

        fm_samples = critic_buffer.build_flow_matching_samples()
        print("[FMManager]")
        print("algorithm_name:", self.args["algo"])
        print("use_fm:", self.use_fm)
        print("use_fm_critic:", self.use_fm_critic)
        print("use_multi_horizon_fm:", self.use_multi_horizon_fm)
        print(
            "multi_horizon_fm_steps:",
            self.multi_horizon_fm_steps if self.use_multi_horizon_fm else 1,
        )
        print("body_state_dim:", self.fm_body_state_dim)
        print()
        print("[FM Target]")
        print("target_seq shape:", fm_samples["target_seq"].shape)
        if "valid_horizon_mask" in fm_samples:
            print("valid_horizon_mask shape:", fm_samples["valid_horizon_mask"].shape)
            print(
                "valid_horizon_mask per-horizon count:",
                fm_samples["valid_horizon_mask"].sum(axis=0).astype(np.float32).tolist(),
            )
        else:
            print("valid_horizon_mask shape: pass")
            print("valid_horizon_mask per-horizon count: pass")
        print()
        print("[Horizon Loss Weight]")
        fm_horizon = int(fm_samples["target_seq"].shape[1])
        fm_horizon_weights = self._build_horizon_weight_info(fm_horizon)["horizon_weights"]
        print("use_horizon_loss_weight:", self.use_horizon_loss_weight)
        print("horizon_weight_type:", self.horizon_weight_type)
        print("horizon_weight_min:", self.horizon_weight_min)
        print("horizon_weights:", fm_horizon_weights.tolist())
        print()
        print("[FM Normalization]")
        print("use_fm_target_normalization:", self.use_fm_target_normalization)
        print("body_state_mean shape:", list(fm_samples["body_state_mean"].shape))
        print("body_state_std shape:", list(fm_samples["body_state_std"].shape))
        print("target_mean shape:", list(fm_samples["target_mean"].shape))
        print("target_std shape:", list(fm_samples["target_std"].shape))
        print("fm_target_norm_std_floor:", self.fm_target_norm_std_floor)
        if "body_history_norm_mean" in fm_samples:
            print("body_history_norm mean:", fm_samples["body_history_norm_mean"])
            print("body_history_norm std:", fm_samples["body_history_norm_std"])
        else:
            print("body_history_norm mean: pass")
            print("body_history_norm std: pass")
        if "target_seq_norm_mean" in fm_samples:
            print("target_seq_norm mean:", fm_samples["target_seq_norm_mean"])
            print("target_seq_norm std:", fm_samples["target_seq_norm_std"])
        else:
            print("target_seq_norm mean: pass")
            print("target_seq_norm std: pass")
        print(
            "critic_fm_feature_space:",
            "original_after_denormalization"
            if self.use_fm_target_normalization
            else "original",
        )

        if fm_train_info is not None:
            print()
            print("[FM Prediction]")
            if fm_train_info.get("pred_velocity") is not None:
                print("pred_velocity shape:", fm_train_info["pred_velocity"].shape)
            else:
                print("pred_velocity shape: pass")
            if fm_train_info.get("pred_velocity_seq") is not None:
                print(
                    "pred_velocity_seq shape:",
                    fm_train_info["pred_velocity_seq"].shape,
                )
                if self.use_fm_critic:
                    print(
                        "fm_feature shape:",
                        list(fm_train_info["pred_velocity"].shape),
                    )
            else:
                print("pred_velocity_seq shape: pass")
                print("fm_feature shape: pass")
            print()
            print("[FM Error Diagnostics]")
            if fm_train_info.get("per_horizon_relative_error") is not None:
                print(
                    "per_horizon_relative_error shape:",
                    list(fm_train_info["per_horizon_relative_error"].shape),
                )
                print(
                    "per_horizon_relative_error:",
                    fm_train_info["per_horizon_relative_error"].tolist(),
                )
            else:
                print("per_horizon_relative_error shape: pass")
                print("per_horizon_relative_error: pass")
            if fm_train_info.get("per_dim_relative_error") is not None:
                print(
                    "per_dim_relative_error shape:",
                    list(fm_train_info["per_dim_relative_error"].shape),
                )
                print(
                    "per_dim_relative_error:",
                    fm_train_info["per_dim_relative_error"].tolist(),
                )
            else:
                print("per_dim_relative_error shape: pass")
                print("per_dim_relative_error: pass")
            print("fm_monitor_error:", fm_train_info.get("fm_monitor_error", 0.0))

        if self.use_aux_value_heads:
            print()
            print("[Auxiliary Value Heads]")
            print("use_aux_value_heads:", self.use_aux_value_heads)
            if getattr(critic_buffer, "aux_value_targets", None) is not None:
                print(
                    "aux_values shape:",
                    list(critic_buffer.aux_value_targets.shape[1:]),
                )
                print(
                    "valid_aux_target_ratio:",
                    float(getattr(critic_buffer, "valid_aux_target_ratio", 0.0)),
                )
            else:
                print("aux_values shape: pass")
                print("valid_aux_target_ratio: 0.0")

        if current_share_obs is not None and self.use_fm_critic:
            print()
            print("current_share_obs shape:", current_share_obs.shape)
            print("critic_buffer fm_features shape:", critic_buffer.fm_features.shape)

        debug_infos = body_state_debug_info
        for env_id, debug_info in enumerate(debug_infos[: min(3, len(debug_infos))]):
            print(f"FM debug env[{env_id}] qpos:", debug_info["qpos"])
            print(f"FM debug env[{env_id}] qvel:", debug_info["qvel"])
            print(f"FM debug env[{env_id}] body_state:", debug_info["body_state"])
        self.debug_printed = True
