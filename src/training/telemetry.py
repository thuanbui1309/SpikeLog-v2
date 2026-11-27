"""Per-epoch gradient diagnostics, measured before gradient clipping."""

import math
import torch


class GradientTelemetry:
    def __init__(self, model):
        self.groups = {"global": list(model.parameters())}
        blocks = getattr(getattr(model, "encoder", None), "blocks", [])
        for index, block in enumerate(blocks, 1):
            self.groups[f"block_{index}"] = list(block.parameters())
        self.norms = {name: [] for name in self.groups}

    def record(self):
        finite = True
        for name, params in self.groups.items():
            norms = [p.grad.detach().norm(2) for p in params if p.grad is not None]
            norm = torch.stack(norms).norm(2).item() if norms else 0.0
            if math.isfinite(norm):
                self.norms[name].append(norm)
            else:
                finite = False
        return finite

    def summary(self):
        return {name: {"mean": sum(values) / len(values), "max": max(values),
                       "min": min(values), "batches": len(values)}
                for name, values in self.norms.items() if values}
