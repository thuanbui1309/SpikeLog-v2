"""SDSA-enhanced SpikeLog (s1/s2/s3): replaces SpikeLog's flat LIF stack with SDSA
blocks that add the cross-event attention SpikeLog lacks. DualSpikeTransformer
scores sequence pairs; s3 additionally prunes tokens by spike firing rate.

References: SDSA — SDT-V2 (ICLR 2024); BSPN — Sorbet (ICML 2025);
Token Pruning — TP-Spikformer (arXiv 2603.00527).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spikingjelly.activation_based import functional as sj_functional
from spikingjelly.activation_based.neuron import LIFNode
from src.models.sdsa import SpikeDrivenSelfAttention


class SDSABlock(nn.Module):
    """Pre-norm Transformer block: SDSA + FFN, each with a residual connection."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        norm_type: str = "bspn",
        use_bias: bool = False,
        tau: float = 2.0,
        v_threshold: float = 0.3,
        ffn_ratio: float = 4.0,
    ):
        super().__init__()
        # SDSA has internal norms; external norm2 is only for the FFN path.
        self.attn = SpikeDrivenSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            norm_type=norm_type,
            use_bias=use_bias,
            tau=tau,
            v_threshold=v_threshold,
        )
        self.norm2 = _make_norm(norm_type, d_model)
        ffn_dim = int(d_model * ffn_ratio)
        # LIF replaces GELU to keep the FFN fully spiking; spikingjelly's reset_net()
        # traverses this Sequential and resets the LIF too.
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=use_bias),
            LIFNode(tau=tau, v_threshold=v_threshold,
                    surrogate_function=_atan_surrogate(), detach_reset=False),
            nn.Linear(ffn_dim, d_model, bias=use_bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) → (B, T, d_model)."""
        x = x + self.attn(x)
        x = x + self.ffn(self.norm2(x))
        return x


class TokenPruner(nn.Module):
    """Dynamic token pruning (TP-Spikformer): keep the top-K tokens by L1 norm
    (a spike-activity proxy) and zero out the rest. Active in both training and
    inference so the model learns sparse patterns.
    """

    def __init__(self, keep_ratio: float = 0.8):
        super().__init__()
        self.keep_ratio = keep_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, D) → (B, T, D) with low-score tokens zeroed (padded)."""
        B, T, D = x.shape
        k = max(1, int(T * self.keep_ratio))

        scores = x.abs().sum(dim=-1)

        _, topk_idx = scores.topk(k, dim=1)

        mask = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)

        return x * mask.unsqueeze(-1).float()


class SpikeTransformerNet(nn.Module):
    """SDSA-based sequence encoder for s1/s2/s3 (replaces SpikeNet's flat LIF stack).

    Args:
        norm_type : "layernorm" (s1) or "bspn" (s2/s3)
        use_bias  : False for neuromorphic (s2/s3), True for ablation (s1)
        prune_after_layers : 1-indexed layer indices after which to prune
        keep_ratio         : fraction of tokens kept per pruning step
    """

    def __init__(
        self,
        emb_dim: int = 300,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        norm_type: str = "bspn",
        use_bias: bool = False,
        tau: float = 2.0,
        v_threshold: float = 0.3,
        prune_after_layers: list[int] | None = None,
        keep_ratio: float = 0.8,
        pruning_strategy: str = "l1",
        pruning_seed: int = 42,
    ):
        super().__init__()
        self.input_proj = nn.Linear(emb_dim, d_model, bias=use_bias)

        self.blocks = nn.ModuleList([
            SDSABlock(d_model, n_heads, norm_type, use_bias, tau, v_threshold)
            for _ in range(n_layers)
        ])

        self.prune_after = set(prune_after_layers or [])
        self.pruner = TokenPruner(keep_ratio) if self.prune_after else None
        if pruning_strategy not in ("l1", "random", "context_l1", "hybrid_context_random"):
            raise ValueError(f"Unknown pruning strategy: {pruning_strategy}")
        if self.prune_after and pruning_strategy == "random":
            from src.models.random_pruning import RandomTokenPruner
            self.pruner = RandomTokenPruner(keep_ratio, pruning_seed)
        if self.prune_after and pruning_strategy == "context_l1":
            from src.models.context_pruning import ContextL1TokenPruner
            self.pruner = ContextL1TokenPruner(keep_ratio)
        if self.prune_after and pruning_strategy == "hybrid_context_random":
            from src.models.hybrid_pruning import HybridContextRandomPruner
            self.pruner = HybridContextRandomPruner(keep_ratio, pruning_seed)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, emb_dim) → (B, d_model), mean-pooled over non-padded tokens."""
        x = self.input_proj(x)  # (B, T, d_model)

        for i, block in enumerate(self.blocks):
            x = block(x)
            if (i + 1) in self.prune_after and self.pruner is not None:
                x = self.pruner(x)

        # Mean-pool, masking out zero (pruned) tokens.
        mask = (x.abs().sum(dim=-1) > 0).float()  # (B, T)
        n = mask.sum(dim=-1, keepdim=True).clamp(min=1)  # (B, 1)
        repr = (x * mask.unsqueeze(-1)).sum(dim=1) / n   # (B, d_model)
        return repr


class DualSpikeTransformer(nn.Module):
    """s1/s2/s3 dual pairwise SNN with SDSA attention: a shared SpikeTransformerNet
    encodes both sequences, and the concatenated representation is scored by a
    Linear head.

    Input:  x1, x2 (B, T, emb_dim)
    Output: score  (B, 1), higher = more anomalous pair
    """

    def __init__(
        self,
        emb_dim: int = 300,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        norm_type: str = "bspn",
        use_bias: bool = False,
        tau: float = 2.0,
        v_threshold: float = 0.3,
        prune_after_layers: list[int] | None = None,
        keep_ratio: float = 0.8,
        pruning_strategy: str = "l1",
        pruning_seed: int = 42,
    ):
        super().__init__()
        self.encoder = SpikeTransformerNet(
            emb_dim=emb_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            norm_type=norm_type,
            use_bias=use_bias,
            tau=tau,
            v_threshold=v_threshold,
            prune_after_layers=prune_after_layers,
            keep_ratio=keep_ratio,
            pruning_strategy=pruning_strategy,
            pruning_seed=pruning_seed,
        )
        self.output_layer = nn.Linear(d_model * 2, 1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        sj_functional.reset_net(self.encoder)
        r1 = self.encoder(x1)
        sj_functional.reset_net(self.encoder)   # reset LIF state between x1 and x2
        r2 = self.encoder(x2)
        return self.output_layer(torch.cat([r1, r2], dim=1))  # (B, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Single-sequence encoding for anomaly scoring."""
        return self.encoder(x)


def _atan_surrogate():
    from spikingjelly.activation_based.surrogate import ATan
    return ATan()


def _make_norm(norm_type: str, d_model: int) -> nn.Module:
    if norm_type == "bspn":
        from src.models.bspn import BitShiftPowerNorm
        return BitShiftPowerNorm(d_model)
    elif norm_type == "tdbn":
        from src.models.tdbn import ThresholdBatchNorm
        return ThresholdBatchNorm(d_model)
    elif norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type!r}")
