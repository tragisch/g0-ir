"""
TinyModel definition from PyTorch Beginner Tutorial:
https://docs.pytorch.org/tutorials/beginner/introyt/modelsyt_tutorial.html
"""

import torch
import torch.nn as nn


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(100, 200)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(200, 10)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        return self.softmax(self.linear2(self.activation(self.linear1(x))))


# Pinned seed for reproducible export
torch.manual_seed(42)

model = TinyModel().eval()
example_inputs = (torch.randn(1, 100),)
GRAPH_NAME = "tinymodel"
