"""PyTorch source models and CPU inference in the PyTorch plugin environment."""

import os
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F


class Network(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case
        with np.load("weights.npz") as weights:
            for name, value in weights.items():
                self.register_buffer(name, torch.from_numpy(value))

    def forward(self, x, y=None, z=None):
        if self.case == "integer":
            return x
        if self.case == "embedding":
            tokens = F.embedding(x, self.w1)
            return tokens.mean(dim=1), tokens.sum(dim=1, keepdim=True)
        if self.case == "dense":
            hidden = F.relu(F.linear(x, self.w1, self.b1))
            logits = F.linear(hidden, self.w2, self.b2)
            return logits, F.softmax(logits, dim=-1)
        if self.case == "cnn":
            conv = F.conv2d(x, self.kernel, padding=1)
            norm = F.batch_norm(conv, self.mean, self.variance + 1, self.scale + 1, self.bias)
            return F.max_pool2d(F.relu(norm), 2)
        if self.case == "dilated":
            conv = F.conv2d(x, self.group_kernel, dilation=2, groups=2)
            return F.avg_pool2d(conv, 2)
        if self.case == "attention":
            probs = F.softmax(torch.bmm(x, y.transpose(1, 2)) * 0.5, dim=-1)
            return torch.bmm(probs, z), probs
        if self.case == "residual":
            norm = F.layer_norm(x, (8,), self.gamma + 1, self.beta)
            return x + F.gelu(norm, approximate="tanh")
        if self.case == "broadcast":
            return torch.sin(x + y) * torch.sigmoid(x - y) / (1 + torch.abs(y)), torch.tanh(x * y)
        raise ValueError(self.case)


def inputs(path):
    with np.load(path) as arrays:
        return tuple(torch.from_numpy(x) for x in arrays.values())


def get_model():
    """Entry point for g0-ir import pytorch --model-script."""
    return Network(os.environ["G0_IR_TEST_CASE"]).eval(), inputs("input-normal.npz")


if __name__ == "__main__":
    with torch.no_grad():
        for variant in sys.argv[1:]:
            if variant == "original":
                model, _ = get_model()
            else:
                model = runpy.run_path(f"{variant}.py")["Model"]().eval()
            for path in Path.cwd().glob("input-*.npz"):
                result = model(*inputs(path))
                if not isinstance(result, (tuple, list)):
                    result = (result,)
                np.savez(f"{variant}-{path.name}", *(x.numpy() for x in result))
