"""Random token selection with an isolated, checkpointable mask RNG."""

import torch
from torch import nn


class RandomTokenPruner(nn.Module):
    """Match L1's active-token budget without ranking tokens by magnitude.

    Keep K=max(1,floor(T*rho)) positions in the same dense tensor. Nonzero
    positions precede zero positions, so the retained nonzero count is
    min(K, nonzero_count), exactly as in L1 top-K for the same input. Selection
    among nonzero positions is uniform; remaining zero slots do not affect
    output. Train/eval use independent CPU generators, leaving model/data/
    reference RNG streams unchanged. RNG states travel with checkpoints.
    """

    def __init__(self, keep_ratio=0.8, seed=42):
        super().__init__()
        if not 0 < keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        self.keep_ratio = keep_ratio
        self._train_rng = torch.Generator(device="cpu").manual_seed(seed)
        self._eval_rng = torch.Generator(device="cpu").manual_seed(seed + 1)

    def forward(self, x):
        batch, length, _ = x.shape
        k = max(1, int(length * self.keep_ratio))
        generator = self._train_rng if self.training else self._eval_rng
        priorities = torch.rand(batch, length, generator=generator).to(x.device)
        # Avoid wasting the random budget on padding/previously zeroed tokens.
        priorities = priorities.masked_fill(~x.detach().ne(0).any(dim=-1), -1.0)
        indices = priorities.topk(k, dim=1).indices
        mask = torch.zeros(batch, length, dtype=torch.bool, device=x.device)
        mask.scatter_(1, indices, True)
        return x * mask.unsqueeze(-1).float()

    def get_extra_state(self):
        return {"train_rng": self._train_rng.get_state(),
                "eval_rng": self._eval_rng.get_state()}

    def set_extra_state(self, state):
        self._train_rng.set_state(state["train_rng"].cpu())
        self._eval_rng.set_state(state["eval_rng"].cpu())
