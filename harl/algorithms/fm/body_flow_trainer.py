"""Trainer for the body-state Flow Matching model."""

import numpy as np
import torch
import torch.nn.functional as F

from harl.utils.fm_tools import build_horizon_loss_weights


class BodyFlowTrainer:
    """Train a body-state Flow Matching model from rollout samples."""

    def __init__(self, args, fm_model, device=torch.device("cpu")):
        self.args = args
        self.fm_model = fm_model
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.use_multi_horizon_fm = args.get("use_multi_horizon_fm", False)
        self.multi_horizon_fm_steps = args.get("multi_horizon_fm_steps", 10)
        self.use_fm_target_normalization = args.get(
            "use_fm_target_normalization", False
        )
        self.fm_target_norm_std_floor = args.get("fm_target_norm_std_floor", 1e-3)
        self.use_horizon_loss_weight = args.get("use_horizon_loss_weight", False)
        self.horizon_weight_type = args.get("horizon_weight_type", "linear")
        self.horizon_weight_min = args.get("horizon_weight_min", 0.05)

        self.fm_lr = args["fm_lr"]
        self.fm_train_epochs = args["fm_train_epochs"]
        self.fm_batch_size = args["fm_batch_size"]
        self.optimizer = torch.optim.Adam(
            self.fm_model.parameters(),
            lr=self.fm_lr,
        )

    def _empty_train_info(self, num_samples, horizon):
        """Create a default FM metrics dict."""
        horizon_weights = (
            build_horizon_loss_weights(
                horizon,
                use_horizon_loss_weight=self.use_horizon_loss_weight,
                horizon_weight_type=self.horizon_weight_type,
                horizon_weight_min=self.horizon_weight_min,
                device=self.device,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return {
            "fm_loss": 0.0,
            "fm_monitor_error": 0.0,
            "per_dim_relative_error_mean": 0.0,
            "per_horizon_relative_error": None,
            "per_dim_relative_error": None,
            "use_fm_target_normalization": self.use_fm_target_normalization,
            "fm_target_norm_std_floor": float(self.fm_target_norm_std_floor),
            "target_mean": None,
            "target_std": None,
            "body_state_mean": None,
            "body_state_std": None,
            "body_history_norm_mean": None,
            "body_history_norm_std": None,
            "target_seq_norm_mean": None,
            "target_seq_norm_std": None,
            "num_samples": int(num_samples),
            "num_updates": 0,
            "pred_velocity": None,
            "pred_velocity_seq": None,
            "target_velocity": None,
            "target_seq": None,
            "valid_horizon_mask": None,
            "z_tau": None,
            "body_history": None,
            "action_all": None,
            "multi_horizon_fm_loss": 0.0,
            "use_horizon_loss_weight": bool(self.use_horizon_loss_weight),
            "horizon_weight_type": self.horizon_weight_type,
            "horizon_weight_min": float(self.horizon_weight_min),
            "horizon_weights": horizon_weights,
            "horizon_weights_min": float(horizon_weights.min()),
            "horizon_weights_max": float(horizon_weights.max()),
            "horizon_weights_mean": float(horizon_weights.mean()),
            "critic_fm_feature_space": (
                "original_after_denormalization"
                if self.use_fm_target_normalization
                else "original"
            ),
        }

    def _reshape_flat_to_seq(self, velocity_flat, horizon, body_state_dim):
        """Reshape flattened FM path-velocity targets to [batch, horizon, dim]."""
        return velocity_flat.reshape(-1, horizon, body_state_dim)

    def _denormalize_path_velocity(
        self, pred_seq_norm, target_mean, target_std
    ):
        """Map normalized FM path-velocity predictions back to original scale."""
        return pred_seq_norm * target_std.unsqueeze(0) + target_mean.unsqueeze(0)

    def _compute_error_diagnostics(
        self,
        pred_seq_original,
        target_seq_original,
        valid_horizon_mask=None,
        eps=1e-8,
    ):
        """Compute per-horizon and per-dimension normalized RMSE diagnostics.

        ``target_seq_original`` is the unflattened body-state delta target
        [batch, horizon, body_state_dim]. ``pred_seq_original`` must be on the same
        original scale even when FM training happens in normalized target space.
        ``valid_horizon_mask`` optionally masks invalid [batch, horizon] targets
        out of both RMSE and target-std statistics.
        """
        error = pred_seq_original - target_seq_original
        if valid_horizon_mask is None:
            valid_horizon_mask = torch.ones(
                target_seq_original.shape[:2],
                device=target_seq_original.device,
                dtype=target_seq_original.dtype,
            )
        else:
            valid_horizon_mask = valid_horizon_mask.to(
                device=target_seq_original.device,
                dtype=target_seq_original.dtype,
            )

        mask = valid_horizon_mask.unsqueeze(-1)
        body_state_dim = target_seq_original.shape[-1]

        per_horizon_count = (valid_horizon_mask.sum(dim=0) * body_state_dim).clamp_min(
            eps
        )
        per_horizon_sse = (error.square() * mask).sum(dim=(0, 2))
        per_horizon_rmse = torch.sqrt(per_horizon_sse / per_horizon_count + eps)
        per_horizon_target_sum = (target_seq_original * mask).sum(dim=(0, 2))
        per_horizon_target_mean = per_horizon_target_sum / per_horizon_count
        per_horizon_var = (
            ((target_seq_original - per_horizon_target_mean.view(1, -1, 1)).square() * mask)
            .sum(dim=(0, 2))
            / per_horizon_count
        )
        per_horizon_std = torch.sqrt(per_horizon_var).clamp_min(eps)
        per_horizon_relative_error = per_horizon_rmse / per_horizon_std
        per_horizon_valid = valid_horizon_mask.sum(dim=0) > 0
        per_horizon_relative_error = torch.where(
            per_horizon_valid,
            per_horizon_relative_error,
            torch.zeros_like(per_horizon_relative_error),
        )

        per_dim_valid_count = mask.sum(dim=(0, 1))
        per_dim_count = per_dim_valid_count.clamp_min(eps).expand(body_state_dim)
        per_dim_sse = (error.square() * mask).sum(dim=(0, 1))
        per_dim_rmse = torch.sqrt(per_dim_sse / per_dim_count + eps)
        per_dim_target_sum = (target_seq_original * mask).sum(dim=(0, 1))
        per_dim_target_mean = per_dim_target_sum / per_dim_count
        per_dim_var = (
            ((target_seq_original - per_dim_target_mean.view(1, 1, -1)).square() * mask)
            .sum(dim=(0, 1))
            / per_dim_count
        )
        per_dim_std = torch.sqrt(per_dim_var).clamp_min(eps)
        per_dim_relative_error = per_dim_rmse / per_dim_std
        per_dim_valid = (per_dim_valid_count > 0).expand(body_state_dim)
        per_dim_relative_error = torch.where(
            per_dim_valid,
            per_dim_relative_error,
            torch.zeros_like(per_dim_relative_error),
        )
        valid_monitor_count = per_horizon_valid.float().sum().clamp_min(1.0)

        return {
            "per_horizon_relative_error": per_horizon_relative_error,
            "per_dim_relative_error": per_dim_relative_error,
            "per_horizon_valid": per_horizon_valid,
            "per_dim_valid": per_dim_valid,
            # Internal FM monitor used only for stop/resume decisions.
            # This is mean(per_horizon_relative_error), not the old global
            # normalized RMSE metric.
            "fm_monitor_error": (
                per_horizon_relative_error * per_horizon_valid.float()
            ).sum()
            / valid_monitor_count,
        }

    def _run(self, fm_samples, update):
        """Run FM forward passes with or without parameter updates."""
        num_samples = fm_samples["z1"].shape[0]
        target_seq_original_all = torch.as_tensor(fm_samples["target_seq"], **self.tpdv)
        horizon = target_seq_original_all.shape[1]
        body_state_dim = target_seq_original_all.shape[2]
        train_info = self._empty_train_info(num_samples, horizon)

        if num_samples == 0:
            return train_info

        if update:
            self.fm_model.train()
        else:
            self.fm_model.eval()

        body_history_original = torch.as_tensor(fm_samples["body_history"], **self.tpdv)
        action_all = torch.as_tensor(fm_samples["action_all"], **self.tpdv)
        # ``target_velocity_original_flat_all`` is not a physical velocity target.
        # In this FM setup it is the flattened body-state delta target.
        target_velocity_original_flat_all = torch.as_tensor(
            fm_samples["z1"], **self.tpdv
        )
        body_state_mean = torch.as_tensor(fm_samples["body_state_mean"], **self.tpdv)
        body_state_std = torch.as_tensor(fm_samples["body_state_std"], **self.tpdv)
        target_mean = torch.as_tensor(fm_samples["target_mean"], **self.tpdv)
        target_std = torch.as_tensor(fm_samples["target_std"], **self.tpdv)
        use_target_normalization = bool(
            fm_samples.get(
                "use_fm_target_normalization", self.use_fm_target_normalization
            )
        )
        body_history_train_all = (
            torch.as_tensor(fm_samples["body_history_norm"], **self.tpdv)
            if use_target_normalization
            else body_history_original
        )
        target_velocity_train_flat_all = (
            torch.as_tensor(fm_samples["z1_norm"], **self.tpdv)
            if use_target_normalization
            else target_velocity_original_flat_all
        )
        valid_horizon_mask = (
            torch.as_tensor(fm_samples["valid_horizon_mask"], **self.tpdv)
            if "valid_horizon_mask" in fm_samples
            else None
        )
        use_multi = self.use_multi_horizon_fm and valid_horizon_mask is not None
        horizon_weights = build_horizon_loss_weights(
            horizon,
            use_horizon_loss_weight=self.use_horizon_loss_weight,
            horizon_weight_type=self.horizon_weight_type,
            horizon_weight_min=self.horizon_weight_min,
            device=self.device,
            dtype=target_velocity_train_flat_all.dtype,
        )

        train_info["use_fm_target_normalization"] = use_target_normalization
        train_info["fm_target_norm_std_floor"] = float(
            fm_samples.get("fm_target_norm_std_floor", self.fm_target_norm_std_floor)
        )
        train_info["body_state_mean"] = body_state_mean.detach().cpu().numpy()
        train_info["body_state_std"] = body_state_std.detach().cpu().numpy()
        train_info["target_mean"] = target_mean.detach().cpu().numpy()
        train_info["target_std"] = target_std.detach().cpu().numpy()
        train_info["body_history_norm_mean"] = fm_samples.get("body_history_norm_mean")
        train_info["body_history_norm_std"] = fm_samples.get("body_history_norm_std")
        train_info["target_seq_norm_mean"] = fm_samples.get("target_seq_norm_mean")
        train_info["target_seq_norm_std"] = fm_samples.get("target_seq_norm_std")

        total_loss = 0.0
        total_per_horizon_relative_error = None
        total_per_horizon_valid = None
        total_per_dim_relative_error = None
        total_per_dim_valid = None
        total_updates = 0
        total_batches = 0
        last_pred_velocity = None
        last_pred_velocity_seq = None
        last_target_velocity = None
        last_target_seq = None
        last_valid_horizon_mask = None
        last_z_tau = None
        last_body_history = None
        last_action_all = None

        epochs = self.fm_train_epochs if update else 1
        for _ in range(epochs):
            indices = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, self.fm_batch_size):
                batch_indices = indices[start : start + self.fm_batch_size]
                body_history_original_batch = body_history_original[batch_indices]
                body_history_train_batch = body_history_train_all[batch_indices]
                action_all_batch = action_all[batch_indices]
                target_velocity_original_flat = target_velocity_original_flat_all[
                    batch_indices
                ]
                target_velocity_train_flat = target_velocity_train_flat_all[
                    batch_indices
                ]
                target_seq_original_batch = target_seq_original_all[batch_indices]
                valid_horizon_mask_batch = (
                    valid_horizon_mask[batch_indices] if use_multi else None
                )

                tau = torch.rand(
                    (batch_indices.shape[0], 1),
                    device=self.device,
                    dtype=torch.float32,
                )
                z_tau = tau * target_velocity_train_flat

                context = torch.enable_grad() if update else torch.no_grad()
                with context:
                    pred_velocity_train_flat = self.fm_model(
                        z_tau,
                        tau,
                        body_history_train_batch,
                        action_all_batch,
                    )
                    if self.use_horizon_loss_weight and horizon > 1:
                        pred_seq_train = self._reshape_flat_to_seq(
                            pred_velocity_train_flat,
                            horizon,
                            body_state_dim,
                        )
                        target_seq_train = self._reshape_flat_to_seq(
                            target_velocity_train_flat,
                            horizon,
                            body_state_dim,
                        )
                        error = (pred_seq_train - target_seq_train) ** 2
                        horizon_weights_view = horizon_weights.view(1, horizon, 1)
                        loss_fm = (error * horizon_weights_view).sum() / (
                            horizon_weights.sum()
                            * pred_seq_train.shape[0]
                            * body_state_dim
                            + 1e-8
                        )
                    else:
                        loss_fm = F.mse_loss(
                            pred_velocity_train_flat, target_velocity_train_flat
                        )

                    if update:
                        self.optimizer.zero_grad()
                        loss_fm.backward()
                        self.optimizer.step()

                with torch.no_grad():
                    pred_seq_train = self._reshape_flat_to_seq(
                        pred_velocity_train_flat.detach(), horizon, body_state_dim
                    )
                    if use_target_normalization:
                        pred_seq_original = self._denormalize_path_velocity(
                            pred_seq_train, target_mean, target_std
                        )
                    else:
                        pred_seq_original = pred_seq_train
                    error_info = self._compute_error_diagnostics(
                        pred_seq_original,
                        target_seq_original_batch.detach(),
                        valid_horizon_mask_batch,
                    )

                total_loss += loss_fm.item()
                batch_per_horizon_relative_error = (
                    error_info["per_horizon_relative_error"].detach().cpu().numpy()
                )
                batch_per_dim_relative_error = (
                    error_info["per_dim_relative_error"].detach().cpu().numpy()
                )
                batch_per_horizon_valid = (
                    error_info["per_horizon_valid"].detach().cpu().numpy().astype(np.float32)
                )
                batch_per_dim_valid = (
                    error_info["per_dim_valid"].detach().cpu().numpy().astype(np.float32)
                )
                if total_per_horizon_relative_error is None:
                    total_per_horizon_relative_error = (
                        batch_per_horizon_relative_error * batch_per_horizon_valid
                    )
                    total_per_horizon_valid = batch_per_horizon_valid
                    total_per_dim_relative_error = (
                        batch_per_dim_relative_error * batch_per_dim_valid
                    )
                    total_per_dim_valid = batch_per_dim_valid
                else:
                    total_per_horizon_relative_error += (
                        batch_per_horizon_relative_error * batch_per_horizon_valid
                    )
                    total_per_horizon_valid += batch_per_horizon_valid
                    total_per_dim_relative_error += (
                        batch_per_dim_relative_error * batch_per_dim_valid
                    )
                    total_per_dim_valid += batch_per_dim_valid
                total_batches += 1
                total_updates += 1 if update else 0
                last_pred_velocity = (
                    pred_seq_original.reshape(pred_seq_original.shape[0], -1)
                    .detach()
                    .cpu()
                    .numpy()
                )
                last_pred_velocity_seq = pred_seq_original.detach().cpu().numpy()
                last_target_velocity = target_velocity_original_flat.detach().cpu().numpy()
                last_target_seq = target_seq_original_batch.detach().cpu().numpy()
                if use_multi:
                    last_valid_horizon_mask = (
                        valid_horizon_mask_batch.detach().cpu().numpy()
                    )
                last_z_tau = z_tau.detach().cpu().numpy()
                last_body_history = body_history_original_batch.detach().cpu().numpy()
                last_action_all = action_all_batch.detach().cpu().numpy()

        train_info["fm_loss"] = total_loss / max(total_batches, 1)
        train_info["multi_horizon_fm_loss"] = train_info["fm_loss"] if use_multi else 0.0
        train_info["per_horizon_relative_error"] = (
            total_per_horizon_relative_error
            / np.maximum(total_per_horizon_valid, 1.0)
        ).astype("float32")
        train_info["per_dim_relative_error"] = (
            total_per_dim_relative_error / np.maximum(total_per_dim_valid, 1.0)
        ).astype("float32")
        train_info["fm_monitor_error"] = float(
            (
                train_info["per_horizon_relative_error"]
                * (total_per_horizon_valid > 0).astype(np.float32)
            ).sum()
            / max(float((total_per_horizon_valid > 0).sum()), 1.0)
        )
        train_info["per_dim_relative_error_mean"] = float(
            (
                train_info["per_dim_relative_error"]
                * (total_per_dim_valid > 0).astype(np.float32)
            ).sum()
            / max(float((total_per_dim_valid > 0).sum()), 1.0)
        )
        train_info["num_updates"] = total_updates
        train_info["pred_velocity"] = last_pred_velocity
        train_info["pred_velocity_seq"] = last_pred_velocity_seq
        train_info["target_velocity"] = last_target_velocity
        train_info["target_seq"] = last_target_seq
        train_info["valid_horizon_mask"] = last_valid_horizon_mask
        train_info["z_tau"] = last_z_tau
        train_info["body_history"] = last_body_history
        train_info["action_all"] = last_action_all
        return train_info

    def train(self, fm_samples):
        """Train the FM model from rollout samples."""
        return self._run(fm_samples, update=True)

    def evaluate(self, fm_samples):
        """Evaluate the FM model on rollout samples without updates."""
        return self._run(fm_samples, update=False)

    def save(self, save_dir):
        """Save FM model and optimizer state."""
        torch.save(
            self.fm_model.state_dict(), str(save_dir) + "/body_flow_model.pt"
        )
        torch.save(
            self.optimizer.state_dict(), str(save_dir) + "/body_flow_optimizer.pt"
        )

    def restore(self, model_dir):
        """Restore FM model state when available."""
        model_path = str(model_dir) + "/body_flow_model.pt"
        optimizer_path = str(model_dir) + "/body_flow_optimizer.pt"
        self.fm_model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        try:
            self.optimizer.load_state_dict(
                torch.load(optimizer_path, map_location=self.device)
            )
        except FileNotFoundError:
            pass
