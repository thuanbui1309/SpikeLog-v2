"""tdBN: Threshold-Dependent Batch Normalization for SNNs.

Reference: Zheng et al., "Going Deeper With Directly-Trained Larger Spiking
Neural Networks" (AAAI 2021).

For pairwise SNN training, ``use_batch_stats=False`` normalizes with running
statistics even during training (still EMA-updated), removing the
batch-dependent gradient noise that otherwise diverges. Inference matches
standard BN, so tdBN folds into the preceding Linear for neuromorphic export:
the BN scale/shift merge into the Linear weights and the bias folds into the
LIF threshold (see ``fold_tdbn_into_linear``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThresholdBatchNorm(nn.Module):
    """Threshold-Dependent Batch Normalization; optionally normalizes with
    running statistics (EMA-updated) instead of per-batch stats.

    Args:
        num_features: last-dim size (d_model)
        alpha: threshold-dependent scaling (learnable)
        momentum: EMA momentum for running stats
        eps: numerical-stability epsilon
    """

    def __init__(
        self,
        num_features: int,
        alpha: float = 1.0,
        momentum: float = 0.01,
        eps: float = 1e-5,
        use_batch_stats: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.use_batch_stats = use_batch_stats  # True = standard BN, False = running-stats only

        self.weight = nn.Parameter(torch.ones(num_features))   # gamma
        self.bias = nn.Parameter(torch.zeros(num_features))    # beta
        self.alpha = nn.Parameter(torch.tensor(alpha))

        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x of shape (B, T, D) or (B, D); returns the same shape."""
        if x.dim() == 3:
            B, T, D = x.shape
            flat = x.reshape(B * T, D)
        elif x.dim() == 2:
            flat = x
        else:
            raise ValueError(f"Expected 2D or 3D input, got {x.dim()}D")

        if self.training and self.use_batch_stats:
            out = F.batch_norm(
                flat,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=True,
                momentum=self.momentum,
                eps=self.eps,
            )
        else:
            # Clone to avoid autograd inplace conflict when encoder is called twice
            rm = self.running_mean.clone()
            rv = self.running_var.clone()

            if self.training and flat.size(0) > 1:
                with torch.no_grad():
                    batch_mean = flat.mean(0)
                    batch_var = flat.var(0, unbiased=False)
                    n = flat.size(0)
                    self.running_mean.lerp_(batch_mean, self.momentum)
                    self.running_var.lerp_(batch_var * n / (n - 1), self.momentum)
                    self.num_batches_tracked += 1

            out = F.batch_norm(
                flat, rm, rv, self.weight, self.bias,
                training=False, eps=self.eps,
            )

        if x.dim() == 3:
            out = out.reshape(B, T, D)

        return out * self.alpha

    def extra_repr(self) -> str:
        return (f"num_features={self.num_features}, "
                f"alpha={self.alpha.item():.3f}, "
                f"momentum={self.momentum}, eps={self.eps}")


def fold_tdbn_into_linear(linear: nn.Linear, tdbn: ThresholdBatchNorm) -> nn.Linear:
    """Fold tdBN into the preceding Linear for neuromorphic export: Linear(W, b) ->
    tdBN becomes Linear(W_new, b_new); the caller then folds b_new into the LIF
    threshold. Returns a new Linear (with bias).
    """
    alpha = tdbn.alpha.data
    gamma = tdbn.weight.data
    beta = tdbn.bias.data
    mu = tdbn.running_mean
    var = tdbn.running_var
    eps = tdbn.eps

    std_inv = 1.0 / torch.sqrt(var + eps)
    w_bn = gamma * std_inv * alpha
    b_bn = (beta - gamma * mu * std_inv) * alpha

    # y = w_bn * (W @ x + b_linear) + b_bn = (w_bn * W) @ x + (w_bn * b_linear + b_bn)
    W = linear.weight.data               # (D_out, D_in)
    W_new = W * w_bn.unsqueeze(1)

    has_bias = linear.bias is not None
    if has_bias:
        b_new = w_bn * linear.bias.data + b_bn
    else:
        b_new = b_bn

    new_linear = nn.Linear(linear.in_features, linear.out_features, bias=True)
    new_linear.weight.data = W_new
    new_linear.bias.data = b_new
    return new_linear
