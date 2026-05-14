import torch
import torch.nn as nn
from harl.models.base.cnn import CNNBase
from harl.models.base.mlp import MLPBase
from harl.models.base.plain_mlp import PlainMLP
from harl.models.base.rnn import RNNLayer
from harl.utils.envs_tools import check, get_shape_from_obs_space
from harl.utils.models_tools import init, get_init_method


class VNet(nn.Module):
    """V Network. Outputs value function predictions given global states."""

    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        """Initialize VNet model.
        Args:
            args: (dict) arguments containing relevant model information.
            cent_obs_space: (gym.Space) centralized observation space.
            device: (torch.device) specifies the device to run on (cpu/gpu).
        """
        super(VNet, self).__init__()
        self.hidden_sizes = args["hidden_sizes"]
        self.initialization_method = args["initialization_method"]
        self.use_naive_recurrent_policy = args["use_naive_recurrent_policy"]
        self.use_recurrent_policy = args["use_recurrent_policy"]
        self.recurrent_n = args["recurrent_n"]
        self.use_fm_critic = args.get("use_fm_critic", False)
        self.use_multi_horizon_fm = args.get("use_multi_horizon_fm", False)
        self.use_aux_value_heads = args.get("use_aux_value_heads", False)
        self.original_critic_obs_dim = args.get("original_critic_obs_dim", None)
        self.fm_feature_dim = args.get("fm_feature_dim", None)
        self.fm_sequence_embed_dim = args.get("fm_sequence_embed_dim", 64)
        self.fm_sequence_encoder_type = args.get("fm_sequence_encoder_type", "mlp")
        self.aux_horizon = args.get("aux_horizon", 10)
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = get_init_method(self.initialization_method)

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        if self.use_fm_critic and self.use_multi_horizon_fm:
            if self.original_critic_obs_dim is None or self.fm_feature_dim is None:
                raise ValueError(
                    "original_critic_obs_dim and fm_feature_dim are required for multi-horizon FM critic."
                )
            self.fm_sequence_encoder = self._build_fm_sequence_encoder(args)
            base_obs_shape = (self.original_critic_obs_dim + self.fm_sequence_embed_dim,)
        else:
            self.fm_sequence_encoder = None
            base_obs_shape = cent_obs_shape

        base = CNNBase if len(base_obs_shape) == 3 else MLPBase
        self.base = base(args, base_obs_shape)

        if self.use_naive_recurrent_policy or self.use_recurrent_policy:
            self.rnn = RNNLayer(
                self.hidden_sizes[-1],
                self.hidden_sizes[-1],
                self.recurrent_n,
                self.initialization_method,
            )

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.v_out = init_(nn.Linear(self.hidden_sizes[-1], 1))
        self.aux_v_out = (
            init_(nn.Linear(self.hidden_sizes[-1], self.aux_horizon))
            if self.use_aux_value_heads
            else None
        )

        self.to(device)

    def _build_fm_sequence_encoder(self, args):
        """Build the FM sequence encoder used before the critic base."""
        if self.fm_sequence_encoder_type != "mlp":
            raise NotImplementedError(
                "Only fm_sequence_encoder_type='mlp' is implemented in this version."
            )
        activation_func = args.get("activation_func", "relu")
        hidden_dim = self.hidden_sizes[-1]
        return PlainMLP(
            [
                self.fm_feature_dim,
                hidden_dim,
                self.fm_sequence_embed_dim,
            ],
            activation_func,
            final_activation_func=activation_func,
        )

    def encode_fm_sequence(self, fm_sequence):
        """Encode an FM feature sequence into a compact embedding."""
        if not self.use_fm_critic or not self.use_multi_horizon_fm:
            raise RuntimeError("encode_fm_sequence requires multi-horizon FM critic.")
        fm_sequence = check(fm_sequence).to(**self.tpdv)
        original_shape = fm_sequence.shape[:-1]
        flat_sequence = fm_sequence.reshape(-1, fm_sequence.shape[-1])
        fm_embed = self.fm_sequence_encoder(flat_sequence)
        return fm_embed.reshape(*original_shape, -1)

    def forward(self, cent_obs, rnn_states, masks, return_aux=False):
        """Compute actions from the given inputs.
        Args:
            cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
            rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
            masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.
        Returns:
            values: (torch.Tensor) value function predictions.
            rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if self.use_fm_critic and self.use_multi_horizon_fm:
            if self.original_critic_obs_dim is None or self.fm_feature_dim is None:
                raise RuntimeError("Multi-horizon FM critic metadata is missing.")
            raw_share_obs = cent_obs[..., : self.original_critic_obs_dim]
            fm_sequence = cent_obs[
                ..., self.original_critic_obs_dim : self.original_critic_obs_dim + self.fm_feature_dim
            ]
            fm_embed = self.encode_fm_sequence(fm_sequence)
            critic_input = torch.cat((raw_share_obs, fm_embed), dim=-1)
        else:
            critic_input = cent_obs

        critic_features = self.base(critic_input)
        if self.use_naive_recurrent_policy or self.use_recurrent_policy:
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
        values = self.v_out(critic_features)
        if self.use_aux_value_heads:
            aux_values = self.aux_v_out(critic_features)
            if return_aux:
                return values, rnn_states, aux_values
        if return_aux:
            return values, rnn_states, None

        return values, rnn_states
