"""Write crates/g0-ir/tests/fixtures/pytorch-template.json: a PyTorch export
with symbolic batch B and sequence S, used by the core test of REQ-DYN-019.

    uv run --project plugins/pytorch --locked python plugins/pytorch/make_template_fixture.py
"""
from pathlib import Path

import torch
from torch import nn

from torch_to_g0_ir import export_model

ROOT = Path(__file__).resolve().parents[2]


class Block(nn.Module):
    """Single-head attention with a two-head reshape and LayerNorm."""

    def __init__(self, dim=8, heads=2):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(b, s, self.heads, -1).transpose(1, 2)
        k = k.reshape(b, s, self.heads, -1).transpose(1, 2)
        v = v.reshape(b, s, self.heads, -1).transpose(1, 2)
        attended = torch.softmax(q @ k.transpose(-2, -1) * 0.5, dim=-1) @ v
        y = self.norm(x + attended.transpose(1, 2).reshape(b, s, d))
        return self.out(y).reshape(b * s, d)


if __name__ == "__main__":
    torch.manual_seed(11)
    export_model(
        Block(), (torch.randn(2, 3, 8),), graph_name="pytorch_template",
        output_path=ROOT / "crates/g0-ir/tests/fixtures/pytorch-template.json",
        dynamic_dims={"B": [(0, 0)], "S": [(0, 1)]},
    )
