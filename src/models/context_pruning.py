"""Parameter-free contextual L1 selection at existing pruning locations."""
import torch
from torch import nn


class ContextL1TokenPruner(nn.Module):
    """Rank nonzero tokens by ||M*x_i - sum_j(x_j)||_1.

    M counts nonzero tokens, while K uses padded length as in legacy pruning.
    Zero vectors remain zero, including when fewer than K tokens are active.
    Float32 scoring is division-free, not an integer deployment implementation.
    """

    def __init__(self, keep_ratio=0.5):
        super().__init__()
        if not 0 < keep_ratio <= 1:
            raise ValueError('keep_ratio must be in (0, 1]')
        self.keep_ratio = keep_ratio

    def forward(self, x):
        batch, length, _ = x.shape
        k = max(1, int(length * self.keep_ratio))
        # Hard Top-K has no scoring gradient, as in the original L1 pruner.
        with torch.no_grad():
            values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            active = values.ne(0).any(dim=-1)
            count = active.sum(dim=1, keepdim=True).unsqueeze(-1)
            total = values.sum(dim=1, keepdim=True)  # zero positions contribute nothing
            scores = (count * values - total).abs().sum(dim=-1)
            scores = scores.masked_fill(~active, -torch.inf)
            indices = scores.topk(k, dim=1).indices
            mask = torch.zeros(batch, length, dtype=torch.bool, device=x.device)
            mask.scatter_(1, indices, True)
        return x * mask.unsqueeze(-1).float()
