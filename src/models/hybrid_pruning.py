"""Fixed 50:50 contextual Top-K and uniform random token selection."""
import torch

from src.models.random_pruning import RandomTokenPruner


class HybridContextRandomPruner(RandomTokenPruner):
    """Retain floor(K/2) contextual tokens, then random unselected positions.

    K and zero-mask semantics match legacy pruning. Nonzero positions outrank
    padding, so min(K, active_count) nonzero tokens survive even when M<K.
    Inherit isolated train/eval RNG streams and checkpoint serialization.
    """

    def forward(self, x):
        batch, length, _ = x.shape
        k = max(1, int(length * self.keep_ratio))
        context_k = k // 2
        with torch.no_grad():
            values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            active = values.ne(0).any(dim=-1)
            count = active.sum(dim=1, keepdim=True).unsqueeze(-1)
            total = values.sum(dim=1, keepdim=True)
            scores = (count * values - total).abs().sum(dim=-1)
            scores = scores.masked_fill(~active, -torch.inf)
            context_indices = scores.topk(context_k, dim=1).indices
            mask = torch.zeros(batch, length, dtype=torch.bool, device=x.device)
            mask.scatter_(1, context_indices, True)
            generator = self._train_rng if self.training else self._eval_rng
            priorities = torch.rand(batch, length, generator=generator).to(x.device)
            priorities = priorities.masked_fill(~active, -1.0)
            priorities = priorities.masked_fill(mask, -torch.inf)
            random_indices = priorities.topk(k - context_k, dim=1).indices
            mask.scatter_(1, random_indices, True)
        return x * mask.unsqueeze(-1).float()
