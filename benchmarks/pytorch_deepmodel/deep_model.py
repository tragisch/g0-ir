"""
DeepModel definition for G0-IR benchmarking.
Architecture: 6-layer Deep MLP (512 -> 1024 -> 1024 -> 512 -> 256 -> 64 -> 10)
Parameters: ~2.3M float32 weights (~9.2 MB)
"""

import torch
import torch.nn as nn


class DeepModel(nn.Module):
    def __init__(self, in_features: int = 512, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 1024)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(1024, 1024)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(1024, 512)
        self.act3 = nn.ReLU()
        self.fc4 = nn.Linear(512, 256)
        self.act4 = nn.ReLU()
        self.fc5 = nn.Linear(256, 64)
        self.act5 = nn.Tanh()
        self.fc6 = nn.Linear(64, num_classes)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.act3(self.fc3(x))
        x = self.act4(self.fc4(x))
        x = self.act5(self.fc5(x))
        x = self.softmax(self.fc6(x))
        return x


# Fixed seed for deterministic initialization
torch.manual_seed(42)

model = DeepModel().eval()
example_inputs = (torch.randn(1, 512),)
GRAPH_NAME = "deep_mlp"
