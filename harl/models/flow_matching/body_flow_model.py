"""Body-state Flow Matching model."""

import torch
import torch.nn as nn
from harl.models.base.plain_mlp import PlainMLP


class BodyFlowModel(nn.Module):
    """Predict body-state velocity fields for FM training."""

    def __init__(self, args):
        super().__init__()
        self.body_state_dim = args["fm_body_state_dim"]
        self.output_dim = args.get("fm_output_dim", self.body_state_dim)
        self.history_len = args["fm_history_len"]
        self.total_action_dim = args["fm_total_action_dim"]
        self.hidden_dim = args["fm_hidden_dim"]
        self.history_embed_dim = args["fm_history_embed_dim"]
        self.action_embed_dim = args["fm_action_embed_dim"]
        self.use_gru = args.get("fm_use_gru", False)
        activation_func = args.get("activation_func", "relu")

        if self.use_gru:
            self.history_encoder = nn.GRU(
                input_size=self.body_state_dim,
                hidden_size=self.history_embed_dim,
                batch_first=True,
            )
        else:
            self.history_encoder = PlainMLP(
                [
                    self.history_len * self.body_state_dim,
                    self.hidden_dim,
                    self.history_embed_dim,
                ],
                activation_func,
                final_activation_func=activation_func,
            )

        self.action_encoder = PlainMLP(
            [self.total_action_dim, self.hidden_dim, self.action_embed_dim],
            activation_func,
            final_activation_func=activation_func,
        )

        self.velocity_net = PlainMLP(
            [
                self.output_dim + 1 + self.history_embed_dim + self.action_embed_dim,
                self.hidden_dim,
                self.hidden_dim,
                self.output_dim,
            ],
            activation_func,
            final_activation_func="identity",
        )

    def encode_history(self, body_history):
        """Encode the history of body states."""
        if self.use_gru:
            _, hidden = self.history_encoder(body_history)
            return hidden[-1]

        return self.history_encoder(body_history.reshape(body_history.shape[0], -1))

    def forward(self, z_tau, tau, body_history, action_all):
        """Predict the velocity field at z_tau."""
        history_embed = self.encode_history(body_history)
        action_embed = self.action_encoder(action_all)
        model_input = torch.cat((z_tau, tau, history_embed, action_embed), dim=-1)
        return self.velocity_net(model_input)
