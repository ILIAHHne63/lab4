"""The 1D table encoder used by older checkpoints."""

import torch
from torch import nn

from lab4_core.network.graph import COLUMNS


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv1d(cin, cout, 3, padding=1),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
        nn.Conv1d(cout, cout, 3, padding=1),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
    )


class TableUNet(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.enc0 = conv_block(3 * len(COLUMNS), width)
        self.enc1 = conv_block(width, 2 * width)
        self.center = conv_block(2 * width, 4 * width)
        self.up1 = nn.ConvTranspose1d(4 * width, 2 * width, 2, stride=2)
        self.up0 = nn.ConvTranspose1d(2 * width, width, 2, stride=2)
        self.dec1 = conv_block(4 * width, 2 * width)
        self.dec0 = conv_block(2 * width, width)
        self.pool = nn.MaxPool1d(2)
        self.context = nn.Linear(2 * width, hidden)

    def forward(self, table):
        a = self.enc0(table)
        b = self.enc1(self.pool(a))
        c = self.center(self.pool(b))
        d = self.dec1(torch.cat((self.up1(c), b), dim=1))
        features = self.dec0(torch.cat((self.up0(d), a), dim=1))
        return torch.tanh(self.context(torch.cat((features.mean(-1), features.amax(-1)), dim=1)))
