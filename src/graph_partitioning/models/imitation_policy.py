"""Independent GraphSAGE action classifier trained by masked cross-entropy."""

from torch.nn import functional as F

from .q_network import GraphSAGEQNetwork


class GraphSAGEImitationPolicy(GraphSAGEQNetwork):
    """Uses the shared GraphSAGE backbone and head with classification logits."""


def masked_cross_entropy(logits, actions, mask):
    if not mask.gather(1, actions[:, None]).all().item():
        raise ValueError("Teacher actions must be valid under the recorded mask")
    return F.cross_entropy(logits.masked_fill(~mask, float("-inf")), actions)
