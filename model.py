"""A table-only 1D U-Net and a three-head categorical DAG decoder."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from lab4.graph import BINARY, COLUMNS, INPUTS, NODE_START, OPS, WEIGHT_START, Graph


def table_tensor(x, y, rows, output_indices):
    """Create [3D, N]: value, measured indicator, target indicator."""
    values = np.full((len(rows), len(COLUMNS)), np.nan)
    values[:, :len(INPUTS)] = x[rows]
    values[:, len(INPUTS) + np.asarray(output_indices, dtype=int)] = y[rows]
    present = np.isfinite(values)
    target = np.zeros_like(present)
    target[:, len(INPUTS) + np.asarray(output_indices, dtype=int)] = True
    return np.concatenate((np.where(present, values, 0.), present, target), axis=1).T.astype(np.float32)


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


class Policy(nn.Module):
    def __init__(self, max_ops=22, width=16, hidden=96):
        super().__init__()
        self.max_ops = max_ops
        self.positions = NODE_START + max_ops
        self.encoder = TableUNet(width, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.roles = nn.Embedding(3, hidden)
        self.tokens = nn.Embedding(len(OPS) + self.positions, hidden)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, len(OPS)), nn.Linear(hidden, self.positions),
             nn.Linear(hidden, self.positions)]
        )

    def decode(self, context, output_counts, *, input_mask, parameter_mask, greedy=False, temperature=1.):
        """The last K generated expressions are attached to the K outputs in order."""
        graphs, logp, entropy, _ = self._decode(
            context, output_counts, input_mask, parameter_mask, greedy, temperature
        )
        return graphs, logp, entropy

    def supervised_loss(self, context, references, *, input_mask, parameter_mask):
        """Token cross-entropy on canonical reference trajectories, including STOP."""
        for graph in references:
            length, outputs = len(graph.nodes), len(graph.roots)
            end = NODE_START + length
            if not outputs or not outputs <= length < self.max_ops:
                raise ValueError("MAX_OPS должен оставлять место для эталонного STOP")
            if graph.roots != tuple(range(end - outputs, end)):
                raise ValueError("Эталонные выходы должны быть последними вершинами")
        _, logp, _, counts = self._decode(
            context, [len(graph.roots) for graph in references],
            input_mask, parameter_mask, False, 1., references,
        )
        return -logp.sum() / counts.sum()

    def _decode(self, context, output_counts, input_mask, parameter_mask, greedy, temperature,
                references=None):
        device = context.device
        batch = len(context)
        state = context
        logp = context.new_zeros(batch)
        entropy = context.new_zeros(batch)
        counts = context.new_zeros(batch)
        graphs = [[] for _ in range(batch)]
        dependent = [[False] * NODE_START for _ in range(batch)]
        running = [True] * batch
        stop = OPS.index("STOP")
        input_mask = np.asarray(input_mask, dtype=bool)
        parameter_mask = np.asarray(parameter_mask, dtype=bool)
        if input_mask.shape != (batch, len(INPUTS)) or parameter_mask.shape != (batch, NODE_START - WEIGHT_START):
            raise ValueError("Размер масок входов и параметров должен совпадать с батчем")
        base_args = np.zeros((batch, self.positions), dtype=bool)
        base_args[:, :len(INPUTS)] = input_mask
        base_args[:, len(INPUTS):WEIGHT_START] = True

        def choose(role, mask, active, targets=None):
            nonlocal state, logp, entropy, counts
            # Inactive rows receive a dummy legal token and contribute zero to the loss.
            mask = np.asarray(mask, dtype=bool)
            active = np.asarray(active, dtype=bool)
            active_tensor = torch.as_tensor(active, device=device)
            mask[~active, 0] = True
            if targets is not None:
                targets = np.where(active, targets, 0)
                if (np.any(targets < 0) or np.any(targets >= mask.shape[1])
                        or not mask[np.arange(batch), targets].all()):
                    raise ValueError(f"Эталонное действие не разрешено на шаге {step + 1}, голова {role}")
            mask = torch.as_tensor(mask, device=device)
            next_state = self.gru(self.roles.weight[role].expand(batch, -1), state)
            logits = self.heads[role](next_state)
            logits = (logits / temperature).masked_fill(~mask, -torch.inf)
            distribution = Categorical(logits=logits)
            if targets is not None:
                token = torch.as_tensor(targets, device=device)
            else:
                token = logits.argmax(-1) if greedy else distribution.sample()
            logp = logp + torch.where(active_tensor, distribution.log_prob(token), 0.)
            entropy = entropy + torch.where(active_tensor, distribution.entropy(), 0.)
            counts = counts + active_tensor
            embedding = self.tokens(token if not role else token + len(OPS))
            state = torch.where(active_tensor[:, None], self.gru(embedding, next_state), state)
            return token.tolist()

        for step in range(self.max_ops):
            target = None if references is None else [
                graph.nodes[step] if step < len(graph.nodes) else ("STOP", 0, -1)
                for graph in references
            ]
            op_mask = np.ones((batch, len(OPS)), dtype=bool)
            op_mask[:, stop] = [step >= k for k in output_counts]
            op_mask[:, OPS.index("SCALE")] = parameter_mask.any(axis=1)
            op_targets = None if target is None else [OPS.index(op) for op, _, _ in target]
            operations = [OPS[i] for i in choose(0, op_mask, running, op_targets)]
            running = [on and op != "STOP" for on, op in zip(running, operations)]
            if not any(running):
                break
            a_mask = base_args.copy()
            for row, op in enumerate(operations):
                old_nodes = NODE_START + len(graphs[row])
                a_mask[row, NODE_START:old_nodes] = True
                if op in {"LOG", "SQUARE", "SCALE"}:
                    a_mask[row, :old_nodes] &= ~np.asarray(dependent[row])
                if op == "LOG":
                    a_mask[row, len(INPUTS)] = False
            first = choose(1, a_mask, running, None if target is None else [a for _, a, _ in target])
            binary = [on and op in BINARY for on, op in zip(running, operations)]
            second = [-1] * batch
            if any(binary):
                b_mask = np.zeros((batch, self.positions), dtype=bool)
                for row, (a, op) in enumerate(zip(first, operations)):
                    old_nodes = NODE_START + len(graphs[row])
                    if op == "SCALE":
                        b_mask[row, WEIGHT_START:NODE_START] = parameter_mask[row]
                    else:
                        b_mask[row] = base_args[row]
                        b_mask[row, NODE_START:old_nodes] = True
                        if op == "DIV" or (op == "MUL" and dependent[row][a]):
                            b_mask[row, :old_nodes] &= ~np.asarray(dependent[row])
                        if op == "DIV":
                            b_mask[row, len(INPUTS)] = False
                choices = choose(2, b_mask, binary, None if target is None else [b for _, _, b in target])
                second = [b if on else -1 for b, on in zip(choices, binary)]
            for row, (on, op, a, b) in enumerate(zip(running, operations, first, second)):
                if on:
                    graphs[row].append((op, a, b))
                    dependent[row].append(op == "SCALE" or dependent[row][a]
                                          or (b >= NODE_START and dependent[row][b]))
        results = [
            Graph(tuple(nodes), tuple(range(NODE_START + len(nodes) - k, NODE_START + len(nodes))))
            for nodes, k in zip(graphs, output_counts)
        ]
        return results, logp, entropy / counts.clamp_min(1), counts
