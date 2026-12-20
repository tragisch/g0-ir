"""
2-layer Transformer Encoder built from standard PyTorch modules.

Defines `model`, `example_inputs`, and `GRAPH_NAME` as expected by
`plugins/pytorch/export.py --model-script`.
"""

import torch
import torch.nn as nn

VOCAB = 1000
SEQ = 16
DIM = 64
HEADS = 4
FF = 128
LAYERS = 2
CLASSES = 8
PAD_ID = 0


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.pos = nn.Embedding(SEQ, DIM)
        layer = nn.TransformerEncoderLayer(
            DIM, HEADS, FF, dropout=0.0, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, LAYERS, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, CLASSES)

    def forward(self, ids, padding):
        # ids: [B, T] int64, padding: [B, T] bool (True = padding token)
        positions = torch.arange(ids.shape[1])
        x = self.embed(ids) + self.pos(positions)
        x = self.encoder(x, src_key_padding_mask=padding)
        return self.head(self.norm(x))


torch.manual_seed(0)
model = TextEncoder().eval()

ids = torch.randint(1, VOCAB, (2, SEQ))
padding = torch.zeros(2, SEQ, dtype=torch.bool)
padding[1, 11:] = True  # second sequence has 11 valid tokens
ids[padding] = PAD_ID
example_inputs = (ids, padding)
GRAPH_NAME = "text_encoder"
