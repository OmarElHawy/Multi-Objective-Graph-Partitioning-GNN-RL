"""Graph-free Q-network with the shared decision features and action head."""

import torch
from torch import nn

from .inputs import DECISION_WIDTH, ModelBatch
from .q_network import ModelSpec, action_head


class MLPQNetwork(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        width = spec.hidden_channels
        self.encoder = nn.Sequential(nn.Linear(DECISION_WIDTH, width), nn.ReLU(), nn.Dropout(spec.dropout),
                                     nn.Linear(width, width), nn.ReLU(), nn.Dropout(spec.dropout))
        self.head = action_head(width + DECISION_WIDTH, width)

    def forward(self, inputs: ModelBatch):
        return self.head(torch.cat((self.encoder(inputs.decision), inputs.decision), dim=1))
