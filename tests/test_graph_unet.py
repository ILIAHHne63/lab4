"""Checks that graph conditioning uses only completed, ordered vertices."""

from pathlib import Path
import unittest

import torch

from data.loader import contexts, load_cases, source_masks
from data.synthetic import synthetic_collection
from lab4_core.losses.cross_entropy import cross_entropy_loss
from lab4_core.network.graph import INPUTS, NODE_START, PARAMETERS, WEIGHT_START
from lab4_core.network.graph_unet import GraphUNet, OP_IDS
from lab4_core.network.unet_gru import TableRowMLP, UNetGRU


DATA = Path(__file__).resolve().parents[1] / "data/prepared"


class GraphUNetTest(unittest.TestCase):
    def test_table_code_is_order_independent_and_uses_the_observed_response(self):
        _, holdout = synthetic_collection()
        table = torch.from_numpy(contexts(holdout[:2], 24))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            encoder = TableRowMLP(hidden=16, layers=3)
        code = encoder(table)
        torch.testing.assert_close(code, encoder(table.flip(-1)), atol=1e-6, rtol=1e-5)
        shortened = table.clone()
        values, _, targets = shortened.chunk(3, dim=1)
        values.mul_(1 - targets)
        self.assertGreater((code - encoder(shortened)).abs().max().item(), 1e-3)
        code.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in encoder.parameters()))

    def test_ordered_edge_channels_and_empty_prefix(self):
        encoder = GraphUNet(NODE_START + 3, 4, 8)
        q, speed = INPUTS.index("q"), INPUTS.index("q_t")
        inputs = torch.zeros((1, len(INPUTS)), dtype=torch.bool)
        inputs[0, [q, speed]] = True
        parameters = torch.zeros((1, len(PARAMETERS)), dtype=torch.bool)
        parameters[0, 0] = True
        prefix = torch.tensor([[[OP_IDS["SUB"], q, speed], [OP_IDS["NEG"], NODE_START, -1]]])
        empty = encoder.adjacency_tensor(prefix[:, :0], inputs, parameters)
        tensor = encoder.adjacency_tensor(prefix, inputs, parameters)
        self.assertEqual(empty[:, :3].count_nonzero().item(), 0)
        self.assertEqual(tensor[0, 0, NODE_START, q].item(), 1)
        self.assertEqual(tensor[0, 1, NODE_START, speed].item(), 1)
        self.assertEqual(tensor[0, 2, NODE_START + 1, NODE_START].item(), 1)
        self.assertEqual(tensor[0, 6 + OP_IDS["SUB"], NODE_START, NODE_START].item(), 1)
        self.assertEqual(tensor[0, 5, WEIGHT_START, WEIGHT_START].item(), 1)
        self.assertEqual(tensor[0, 5, WEIGHT_START + 1, WEIGHT_START + 1].item(), 0)

    def test_teacher_forcing_encodes_only_previous_vertices_and_backpropagates(self):
        case = next(case for case in load_cases(DATA) if case["name"] == "t09_pendulum_measurement")
        model = UNetGRU(max_ops=6, width=4, hidden=12, graph_unet_width=4).train()
        prefixes = []
        handle = model.graph_encoder.register_forward_pre_hook(
            lambda module, args: prefixes.append(args[0].detach().clone())
        )
        table = torch.from_numpy(contexts([case], 24))
        loss = cross_entropy_loss(model, model.encoder(table), [case["reference"]], source_masks([case]))
        loss.backward()
        handle.remove()

        reference = case["reference"].nodes
        self.assertEqual([prefix.shape[1] for prefix in prefixes], list(range(len(reference) + 1)))
        for step, prefix in enumerate(prefixes):
            self.assertEqual(prefix[0].tolist(), [[OP_IDS[op], a, b] for op, a, b in reference[:step]])
        gradient = model.graph_encoder.encoder[0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertGreater(gradient.abs().sum().item(), 0)
