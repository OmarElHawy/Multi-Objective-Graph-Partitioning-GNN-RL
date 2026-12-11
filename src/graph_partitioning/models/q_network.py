"""GraphSAGE Q-network and shared model specification."""

from dataclasses import dataclass

import torch
from torch import nn

from .graphsage import GraphSAGEEncoder
from .inputs import DECISION_WIDTH, PARTITIONS, ModelBatch


@dataclass(frozen=True)
class ModelSpec:
    method: str
    hidden_channels: int
    dropout: float
    layers: int
    aggregation: str
    activation: str

    def __post_init__(self):
        if self.layers != 2 or self.aggregation != "mean" or self.activation != "relu":
            raise ValueError("Expected the approved two-layer mean GraphSAGE architecture")
        if self.hidden_channels < 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid hidden size or dropout")
        if self.method not in ("mlp_dqn", "graphsage_dqn", "imitation"):
            raise ValueError(f"Unknown learned method {self.method}")

    @property
    def uses_graph(self) -> bool:
        return self.method != "mlp_dqn"


def action_head(width: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, PARTITIONS))


class GraphSAGEQNetwork(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        hidden = spec.hidden_channels
        self.encoder = GraphSAGEEncoder(hidden, spec.dropout)
        self.head = action_head(hidden + DECISION_WIDTH, hidden)

    def forward(self, inputs: ModelBatch):
        if inputs.graph is None or inputs.current_indices is None:
            raise ValueError("GraphSAGE requires a nonterminal graph batch")
        nodes = self.encoder(inputs.graph.x, inputs.graph.edge_index)
        current = nodes.index_select(0, inputs.current_indices)
        return self.head(torch.cat((current, inputs.decision), dim=1))


def build_model(spec: ModelSpec) -> nn.Module:
    if spec.method == "mlp_dqn":
        from .mlp import MLPQNetwork
        return MLPQNetwork(spec)
    if spec.method == "imitation":
        from .imitation_policy import GraphSAGEImitationPolicy
        return GraphSAGEImitationPolicy(spec)
    return GraphSAGEQNetwork(spec)
