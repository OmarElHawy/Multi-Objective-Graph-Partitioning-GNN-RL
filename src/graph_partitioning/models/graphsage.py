"""Two mean-aggregation PyG GraphSAGE layers for dynamic partition states."""

from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv

from .inputs import NODE_WIDTH


class GraphSAGEEncoder(nn.Module):
    def __init__(self, hidden_channels: int, dropout: float) -> None:
        super().__init__()
        self.first = SAGEConv(NODE_WIDTH, hidden_channels, aggr="mean")
        self.second = SAGEConv(hidden_channels, hidden_channels, aggr="mean")
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        hidden = self.dropout(F.relu(self.first(x, edge_index)))
        return self.dropout(F.relu(self.second(hidden, edge_index)))
