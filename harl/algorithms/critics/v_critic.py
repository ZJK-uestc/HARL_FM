"""V Critic."""
import torch
import torch.nn as nn
from harl.utils.models_tools import (
    get_grad_norm,
    huber_loss,
    mse_loss,
    update_linear_schedule,
)
from harl.utils.envs_tools import check
from harl.utils.fm_tools import build_horizon_loss_weights, compute_aux_value_loss
from harl.models.value_function_models.v_net import VNet


class VCritic:
    """V Critic.
    Critic that learns a V-function.
    """

    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        self.args = args
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.clip_param = args["clip_param"]
        self.critic_epoch = args["critic_epoch"]
        self.critic_num_mini_batch = args["critic_num_mini_batch"]
        self.data_chunk_length = args["data_chunk_length"]
        self.value_loss_coef = args["value_loss_coef"]
        self.aux_value_loss_coef = args.get("aux_value_loss_coef", 0.2)
        self.use_horizon_loss_weight = args.get("use_horizon_loss_weight", False)
        self.horizon_weight_type = args.get("horizon_weight_type", "linear")
        self.horizon_weight_min = args.get("horizon_weight_min", 0.05)
        self.max_grad_norm = args["max_grad_norm"]
        self.huber_delta = args["huber_delta"]

        self.use_recurrent_policy = args["use_recurrent_policy"]
        self.use_naive_recurrent_policy = args["use_naive_recurrent_policy"]
        self.use_max_grad_norm = args["use_max_grad_norm"]
        self.use_clipped_value_loss = args["use_clipped_value_loss"]
        self.use_huber_loss = args["use_huber_loss"]
        self.use_policy_active_masks = args["use_policy_active_masks"]

        self.critic_lr = args["critic_lr"]
        self.opti_eps = args["opti_eps"]
        self.weight_decay = args["weight_decay"]

        self.share_obs_space = cent_obs_space
        self.fm_manager = None

        self.critic = VNet(args, self.share_obs_space, self.device)

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.critic_lr,
            eps=self.opti_eps,
            weight_decay=self.weight_decay,
        )

    def get_horizon_loss_weight_info(self, horizon):
        """Return scalar logging info for critic-side horizon weighting."""
        horizon_weights = build_horizon_loss_weights(
            horizon,
            use_horizon_loss_weight=self.use_horizon_loss_weight,
            horizon_weight_type=self.horizon_weight_type,
            horizon_weight_min=self.horizon_weight_min,
            device=self.device,
        )
        return {
            "use_horizon_loss_weight": float(
                1.0 if self.use_horizon_loss_weight else 0.0
            ),
            "horizon_weight_type": self.horizon_weight_type,
            "horizon_weight_min": float(self.horizon_weight_min),
            "horizon_weights_min": float(horizon_weights.min().item()),
            "horizon_weights_max": float(horizon_weights.max().item()),
            "horizon_weights_mean": float(horizon_weights.mean().item()),
        }

    def lr_decay(self, episode, episodes):
        """Decay the actor and critic learning rates.
        Args:
            episode: (int) current training episode.
            episodes: (int) total number of training episodes.
        """
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_values(self, cent_obs, rnn_states_critic, masks, return_aux=False):
        """Get value function predictions.
        Args:
            cent_obs: (np.ndarray) centralized input to the critic.
            rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
            masks: (np.ndarray) denotes points at which RNN states should be reset.
        Returns:
            values: (torch.Tensor) value function predictions.
            rnn_states_critic: (torch.Tensor) updated critic network RNN states.
        """
        outputs = self.critic(
            cent_obs, rnn_states_critic, masks, return_aux=return_aux
        )
        if return_aux:
            if len(outputs) == 3:
                values, rnn_states_critic, aux_values = outputs
                return values, rnn_states_critic, aux_values
            values, rnn_states_critic = outputs
            return values, rnn_states_critic, None
        values, rnn_states_critic = outputs
        return values, rnn_states_critic

    def cal_aux_value_loss(
        self, aux_values, aux_target_batch, aux_valid_mask_batch, value_normalizer=None
    ):
        """Calculate auxiliary horizon value loss."""
        if self.fm_manager is not None:
            return self.fm_manager.compute_aux_value_loss(
                aux_values,
                aux_target_batch,
                aux_valid_mask_batch,
                value_normalizer=value_normalizer,
            )
        return compute_aux_value_loss(
            aux_values,
            aux_target_batch,
            aux_valid_mask_batch,
            value_normalizer=value_normalizer,
            use_horizon_loss_weight=self.use_horizon_loss_weight,
            horizon_weight_type=self.horizon_weight_type,
            horizon_weight_min=self.horizon_weight_min,
        )

    def cal_value_loss(
        self, values, value_preds_batch, return_batch, value_normalizer=None
    ):
        """Calculate value function loss.
        Args:
            values: (torch.Tensor) value function predictions.
            value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
            return_batch: (torch.Tensor) reward to go returns.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            value_loss: (torch.Tensor) value function loss.
        """
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(
            -self.clip_param, self.clip_param
        )
        if value_normalizer is not None:
            value_normalizer.update(return_batch)
            error_clipped = (
                value_normalizer.normalize(return_batch) - value_pred_clipped
            )
            error_original = value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self.use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self.use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        value_loss = value_loss.mean()

        return value_loss

    def update(self, sample, value_normalizer=None):
        """Update critic network.
        Args:
            sample: (Tuple) contains data batch with which to update networks.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            value_loss: (torch.Tensor) value function loss.
            aux_value_loss: (torch.Tensor) auxiliary value loss.
            valid_aux_target_ratio: (float) fraction of valid aux targets.
            critic_grad_norm: (torch.Tensor) gradient norm from critic update.
        """
        if self.critic.use_aux_value_heads:
            (
                share_obs_batch,
                rnn_states_critic_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                aux_target_batch,
                aux_valid_mask_batch,
            ) = sample
        else:
            (
                share_obs_batch,
                rnn_states_critic_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
            ) = sample

        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)

        if self.critic.use_aux_value_heads:
            values, _, aux_values = self.get_values(
                share_obs_batch,
                rnn_states_critic_batch,
                masks_batch,
                return_aux=True,
            )
        else:
            values, _ = self.get_values(
                share_obs_batch, rnn_states_critic_batch, masks_batch
            )

        value_loss = self.cal_value_loss(
            values, value_preds_batch, return_batch, value_normalizer=value_normalizer
        )
        aux_value_loss = torch.zeros(1, device=self.device, dtype=torch.float32)
        valid_aux_target_ratio = 0.0
        if self.critic.use_aux_value_heads:
            aux_target_batch = check(aux_target_batch).to(**self.tpdv)
            aux_valid_mask_batch = check(aux_valid_mask_batch).to(**self.tpdv)
            aux_value_loss, valid_aux_target_ratio = self.cal_aux_value_loss(
                aux_values,
                aux_target_batch,
                aux_valid_mask_batch,
                value_normalizer=value_normalizer,
            )

        self.critic_optimizer.zero_grad()

        total_loss = value_loss * self.value_loss_coef
        if self.critic.use_aux_value_heads:
            total_loss = total_loss + self.aux_value_loss_coef * aux_value_loss
        total_loss.backward()

        if self.use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.max_grad_norm
            )
        else:
            critic_grad_norm = get_grad_norm(self.critic.parameters())

        self.critic_optimizer.step()

        return value_loss, aux_value_loss, valid_aux_target_ratio, critic_grad_norm

    def train(self, critic_buffer, value_normalizer=None):
        """Perform a training update using minibatch GD.
        Args:
            critic_buffer: (OnPolicyCriticBufferEP or OnPolicyCriticBufferFP) buffer containing training data related to critic.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """

        train_info = {}

        train_info["value_loss"] = 0
        train_info["aux_value_loss"] = 0
        train_info["critic_grad_norm"] = 0
        train_info["valid_aux_target_ratio"] = 0
        train_info["aux_value_loss_coef"] = float(self.aux_value_loss_coef)

        if self.critic.use_aux_value_heads:
            critic_buffer.prepare_aux_value_targets(value_normalizer)

        for _ in range(self.critic_epoch):
            if self.use_recurrent_policy:
                data_generator = critic_buffer.recurrent_generator_critic(
                    self.critic_num_mini_batch, self.data_chunk_length
                )
            elif self.use_naive_recurrent_policy:
                data_generator = critic_buffer.naive_recurrent_generator_critic(
                    self.critic_num_mini_batch
                )
            else:
                data_generator = critic_buffer.feed_forward_generator_critic(
                    self.critic_num_mini_batch
                )

            for sample in data_generator:
                value_loss, aux_value_loss, valid_aux_target_ratio, critic_grad_norm = self.update(
                    sample, value_normalizer=value_normalizer
                )

                train_info["value_loss"] += value_loss.item()
                train_info["aux_value_loss"] += aux_value_loss.item()
                train_info["critic_grad_norm"] += critic_grad_norm
                train_info["valid_aux_target_ratio"] += valid_aux_target_ratio

        num_updates = self.critic_epoch * self.critic_num_mini_batch

        for k, _ in train_info.items():
            if k.endswith("_coef"):
                continue
            train_info[k] /= num_updates

        if self.critic.use_aux_value_heads:
            eps = 1e-8
            main_value_loss = train_info["value_loss"]
            aux_value_loss = train_info["aux_value_loss"]
            train_info["raw_aux_main_loss_ratio"] = aux_value_loss / (
                main_value_loss + eps
            )
            train_info["weighted_aux_main_loss_ratio"] = (
                self.aux_value_loss_coef * aux_value_loss
            ) / (self.value_loss_coef * main_value_loss + eps)

        aux_horizon = self.critic.aux_horizon if self.critic.use_aux_value_heads else 1
        train_info.update(self.get_horizon_loss_weight_info(aux_horizon))

        return train_info

    def prep_training(self):
        """Prepare for training."""
        self.critic.train()

    def prep_rollout(self):
        """Prepare for rollout."""
        self.critic.eval()
