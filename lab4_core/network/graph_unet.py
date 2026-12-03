"""Encode the ordered edges and node types of a partially generated graph."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lab4_core.network.graph import INPUTS, NODE_START, OPS, WEIGHT_START


OP_IDS = {operation: index for index, operation in enumerate(OPS) if operation != "STOP"}
GRAPH_CHANNELS = (
    "first_argument", "second_argument", "single_argument",
    "input", "constant", "parameter", *OP_IDS,
)


class GraphUNet(nn.Module):
    def __init__(self, positions, width, hidden):
        super().__init__()
        self.size = positions + positions % 2
        self.register_buffer("slots", torch.arange(self.size), persistent=False)

        self.encoder = nn.Sequential(
            nn.Conv2d(len(GRAPH_CHANNELS), width, 3, padding=1),
            nn.GroupNorm(1, width),
            nn.SiLU(),
        )
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.GroupNorm(1, 2 * width),
            nn.SiLU(),
        )
        self.up = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.decoder = nn.Sequential(
            nn.Conv2d(2 * width, width, 3, padding=1),
            nn.GroupNorm(1, width),
            nn.SiLU(),
        )
        self.project = nn.Linear(2 * width, hidden)

    def adjacency_tensor(self, prefix, input_mask, parameter_mask):
        """For each completed operation, put its argument edges in separate channels."""
        tensor = self.project.weight.new_zeros((len(prefix), len(GRAPH_CHANNELS), self.size, self.size))

        inputs = self.slots[:len(INPUTS)]
        constants = self.slots[len(INPUTS):WEIGHT_START]
        parameters = self.slots[WEIGHT_START:NODE_START]
        tensor[:, 3, inputs, inputs] = input_mask.to(tensor.dtype)
        tensor[:, 4, constants, constants] = 1
        tensor[:, 5, parameters, parameters] = parameter_mask.to(tensor.dtype)

        # Each prefix entry is (operation ID, first argument, second argument).
        # Unused slots have operation ID -1. Unary operations have second argument -1.
        batches, node_offsets = (prefix[..., 0] >= 0).nonzero(as_tuple=True)
        operation, first, second = prefix[batches, node_offsets].unbind(dim=-1)
        receivers = NODE_START + node_offsets
        binary = second >= 0

        tensor[batches, 6 + operation, receivers, receivers] = 1
        tensor[batches, torch.where(binary, 0, 2), receivers, first] = 1
        tensor[batches[binary], 1, receivers[binary], second[binary]] = 1
        return tensor

    def _encode(self, prefix, input_mask, parameter_mask):
        adjacency = self.adjacency_tensor(prefix, input_mask, parameter_mask)
        skip = self.encoder(adjacency)
        features = self.decoder(torch.cat((skip, self.up(self.bottleneck(skip))), dim=1))
        pooled = torch.cat((features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=-1)
        return torch.tanh(self.project(pooled))

    def forward(self, prefix, input_mask, parameter_mask):
        if self.training and torch.is_grad_enabled():
            # Save the compact prefix across steps and rebuild the dense maps in backward.
            return checkpoint(self._encode, prefix, input_mask, parameter_mask,
                              use_reentrant=False, preserve_rng_state=False)
        return self._encode(prefix, input_mask, parameter_mask)
