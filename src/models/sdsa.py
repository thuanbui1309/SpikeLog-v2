"""SDSA: Spike-Driven Self-Attention — neuromorphic attention using AND +
accumulate on binary LIF spikes (AND -> popcount -> accumulate) instead of
float matmul-softmax, so it needs only AND, integer addition, and comparison.

Reference: SDT-V2 (ICLR 2024) — Meta Spike-Driven Transformer.

Attention output stays float during training (binary output is too sparse for
anomaly-score regression); attn_lif/out_lif are added only at Lava export,
following the train-with-float, deploy-with-spike convention.
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based.neuron import LIFNode

from src.models.bspn import BitShiftPowerNorm


class SpikeDrivenSelfAttention(nn.Module):
    """Spike-Driven Self-Attention (SDSA): AND + accumulate on binary spikes in
    place of matmul attention. norm_type in {bspn, tdbn, layernorm};
    use_bias=False keeps the Linear layers neuromorphic.
    """

    def __init__(self, d_model: int, n_heads: int, norm_type: str = "bspn",
                 use_bias: bool = False, tau: float = 2.0, v_threshold: float = 0.3):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = self.d_k  # integer scaling for popcount scores
        self._attn_weights = None  # stored for visualization

        self.q_linear = nn.Linear(d_model, d_model, bias=use_bias)
        self.k_linear = nn.Linear(d_model, d_model, bias=use_bias)
        self.v_linear = nn.Linear(d_model, d_model, bias=use_bias)
        self.out_linear = nn.Linear(d_model, d_model, bias=use_bias)

        def _make_norm(d):
            if norm_type == "bspn":
                return BitShiftPowerNorm(d)
            elif norm_type == "tdbn":
                from src.models.tdbn import ThresholdBatchNorm
                return ThresholdBatchNorm(d)
            else:
                return nn.LayerNorm(d)

        self.q_norm = _make_norm(d_model)
        self.k_norm = _make_norm(d_model)
        self.v_norm = _make_norm(d_model)

        self.q_lif = LIFNode(tau=tau, v_threshold=v_threshold,
                             surrogate_function=_atan_surrogate(),
                             detach_reset=False)
        self.k_lif = LIFNode(tau=tau, v_threshold=v_threshold,
                             surrogate_function=_atan_surrogate(),
                             detach_reset=False)
        self.v_lif = LIFNode(tau=tau, v_threshold=v_threshold,
                             surrogate_function=_atan_surrogate(),
                             detach_reset=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward over an optional temporal dim.

        Args:
            x: (B, T, L, D) with temporal T, or (B, L, D).
        Returns:
            same shape as input.
        """
        has_time = x.dim() == 4
        if has_time:
            B, T, L, D = x.shape
            outputs = []
            for t in range(T):
                out_t = self._forward_single(x[:, t])
                outputs.append(out_t)
            return torch.stack(outputs, dim=1)
        else:
            return self._forward_single(x)

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor:
        """Attention for a single timestep; x and output are (B, L, D)."""
        B, L, D = x.shape

        q = self.q_lif(self.q_norm(self.q_linear(x)))  # (B, L, D) binary spikes
        k = self.k_lif(self.k_norm(self.k_linear(x)))
        v = self.v_lif(self.v_norm(self.v_linear(x)))

        # multi-head: (B, n_heads, L, d_k)
        q = q.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        # binary Q,K → matmul = integer popcount scores (no softmax)
        attn_scores = torch.matmul(q, k.transpose(-2, -1))  # (B, H, L, L)
        # scale by 1/d_k for training stability (folded out in Lava export)
        attn_scores = attn_scores / self.scale
        self._attn_weights = attn_scores.detach()

        out = torch.matmul(attn_scores, v)  # accumulate V

        # output projection stays float for training
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_linear(out)

    # No custom .reset(): spikingjelly's reset_net() already handles LIF nodes;
    # a custom .reset() on a non-MemoryModule floods the log with per-epoch warnings.


def _atan_surrogate():
    """ATan surrogate gradient function for LIF neurons."""
    from spikingjelly.activation_based.surrogate import ATan
    return ATan()
