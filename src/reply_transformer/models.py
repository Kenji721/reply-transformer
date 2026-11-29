import torch
from torch import nn
from torch.nn import functional as F

from .config import EOS, WINDOW


class Decoder(nn.Module):
    def __init__(self, vocab_size=EOS + 1, context=WINDOW, width=64, heads=4, layers=2, ff_width=256):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context, width)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, ff_width, dropout=0, batch_first=True,
                                       activation="gelu", norm_first=True)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(width)

    def forward(self, ids):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)
        hidden = self.token(ids) + self.position(positions)
        mask = torch.ones(length, length, device=ids.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask, is_causal=True)
        return F.linear(self.norm(hidden), self.token.weight)
