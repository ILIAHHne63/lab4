"""A table MLP and a graph-conditioned, three-head categorical DAG decoder."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from lab4_core.network.graph import BINARY, COLUMNS, INPUTS, NODE_START, OPS, WEIGHT_START, Graph
from lab4_core.network.graph_unet import GraphUNet, OP_IDS


OPERATION, FIRST_ARGUMENT, SECOND_ARGUMENT = range(3)
STOP_VERTEX = ("STOP", 0, -1)


@dataclass
class DecodedGraphs:
    graphs: list[Graph]
    log_prob: torch.Tensor
    entropy: torch.Tensor
    action_count: torch.Tensor


class TableMLP(nn.Sequential):
    """Полносвязный кодировщик окна наблюдений [батч, каналы, строки]."""

    def __init__(self, rows, hidden):
        features = 3 * len(COLUMNS) * rows
        super().__init__(
            nn.Flatten(start_dim=1),
            nn.Linear(features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )


class TableRowMLP(nn.Module):
    """Learn a representation of each observation and pool it across rows."""

    def __init__(self, hidden, layers):
        super().__init__()
        row_layers = [nn.Linear(3 * len(COLUMNS), hidden), nn.SiLU()]
        for _ in range(layers - 1):
            row_layers.extend((nn.Linear(hidden, hidden), nn.SiLU()))
        self.rows = nn.Sequential(*row_layers)
        self.project = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.Tanh())

    def forward(self, table):
        rows = self.rows(table.transpose(1, 2))
        pooled = (rows.mean(dim=1), rows.std(dim=1, unbiased=False), rows.amax(dim=1))
        return self.project(torch.cat(pooled, dim=1))


class TableRelationMLP(nn.Module):
    """Encode rows and input–output relationships independently of row order."""

    def __init__(self, hidden):
        super().__init__()
        inputs = len(INPUTS)
        pairs = torch.triu_indices(inputs, inputs)
        self.register_buffer("pairs", pairs, persistent=False)
        self.rows = nn.Sequential(
            nn.Linear(3 * len(COLUMNS), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.relations = nn.Sequential(
            nn.Linear(inputs + pairs.shape[1], hidden, bias=False),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.project = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.Tanh())

    @staticmethod
    def normalize_window(values):
        centered = values - values.mean(dim=-1, keepdim=True)
        scale = centered.square().mean(dim=-1, keepdim=True).clamp_min(.02).sqrt()
        return centered / scale

    def forward(self, table):
        values, _, target_mask = table.chunk(3, dim=1)
        inputs = self.normalize_window(values[:, :len(INPUTS)])
        targets = self.normalize_window((values * target_mask).sum(dim=1, keepdim=True))

        # Linear and quadratic input dependencies weighted by the observed response.
        xy = inputs * targets
        quadratic = xy @ inputs.transpose(1, 2) / table.shape[-1]
        relations = torch.cat((xy.mean(dim=-1), quadratic[:, self.pairs[0], self.pairs[1]]), dim=1)
        rows = self.rows(table.transpose(1, 2))
        pooled = (rows.mean(dim=1), rows.std(dim=1, unbiased=False), self.relations(relations))
        return self.project(torch.cat(pooled, dim=1))


class UNetGRU(nn.Module):
    """Кодирует таблицу [батч, каналы, строки] и строит граф тремя головами."""

    def __init__(self, max_ops=22, width=16, hidden=96, graph_unet_width=0,
                 *, data_encoder="mlp", context_rows=24, table_layers=3):
        super().__init__()
        self.max_ops = max_ops
        self.positions = NODE_START + max_ops
        if data_encoder == "row_mlp":
            self.encoder = TableRowMLP(hidden, table_layers)
        elif data_encoder == "relation_mlp":
            self.encoder = TableRelationMLP(hidden)
        elif data_encoder == "mlp":
            self.encoder = TableMLP(context_rows, hidden)
        elif data_encoder == "unet1d":
            from lab4_core.network.legacy_table_encoder import TableUNet

            self.encoder = TableUNet(width, hidden)
        else:
            raise ValueError(f"Неизвестный кодировщик данных: {data_encoder}")
        self.gru = nn.GRUCell(hidden, hidden)
        self.roles = nn.Embedding(3, hidden)
        self.tokens = nn.Embedding(len(OPS) + self.positions, hidden)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, len(OPS)), nn.Linear(hidden, self.positions),
             nn.Linear(hidden, self.positions)]
        )
        self.graph_encoder = None
        if graph_unet_width:
            self.graph_encoder = GraphUNet(self.positions, graph_unet_width, hidden)
            self.fuse_context = nn.Linear(2 * hidden, hidden)

    def build_graphs(self, context, output_counts, *, input_mask, parameter_mask,
                     references=None, greedy=False, temperature=1.):
        """Собирает граф по вершинам и записывает вероятности выбранных действий.

        references задаёт эталонные действия для CE. Для свободной генерации
        головы выбирают действия сами, сэмплированием или по максимуму.
        """
        if references is not None:
            self._check_references(references)

        device = context.device
        batch_size = len(context)
        state = context
        log_prob = context.new_zeros(batch_size)
        entropy = context.new_zeros(batch_size)
        action_count = context.new_zeros(batch_size)
        nodes = [[] for _ in range(batch_size)]
        depends_on_weights = [[False] * NODE_START for _ in range(batch_size)]
        active = np.ones(batch_size, dtype=bool)

        input_mask = np.asarray(input_mask, dtype=bool)
        parameter_mask = np.asarray(parameter_mask, dtype=bool)
        sources = np.zeros((batch_size, self.positions), dtype=bool)
        sources[:, :len(INPUTS)] = input_mask
        sources[:, len(INPUTS):WEIGHT_START] = True
        if self.graph_encoder is not None:
            graph_input_mask = torch.as_tensor(input_mask, device=device)
            graph_parameter_mask = torch.as_tensor(parameter_mask, device=device)
            prefix = np.full((batch_size, self.max_ops, 3), -1, dtype=np.int64)

        def choose(head, mask, participating, target=None):
            nonlocal state, log_prob, entropy, action_count
            chosen, state, logp, action_entropy = self._choose_action(
                head, state, mask, participating, target, greedy, temperature
            )
            log_prob = log_prob + logp
            entropy = entropy + action_entropy
            action_count = action_count + torch.as_tensor(participating, device=device)
            return chosen

        for step in range(self.max_ops):
            # 1. Подаём в GRU контекст таблицы и уже завершённые вершины.
            if self.graph_encoder is not None:
                completed = torch.tensor(prefix[:, :step], device=device)
                graph_context = self.graph_encoder(completed, graph_input_mask, graph_parameter_mask)
                fused = self.fuse_context(torch.cat((context, graph_context), dim=-1))
                running = torch.as_tensor(active, device=device)[:, None]
                state = torch.where(running, self.gru(fused, state), state)

            # 2. Для CE берём одну эталонную вершину. Для RL и вывода цели нет.
            target_ops = target_first = target_second = None
            if references is not None:
                reference_nodes = [
                    graph.nodes[step] if step < len(graph.nodes) else STOP_VERTEX
                    for graph in references
                ]
                target_ops = [OPS.index(op) for op, _, _ in reference_nodes]
                target_first = [first for _, first, _ in reference_nodes]
                target_second = [second for _, _, second in reference_nodes]

            # 3. Выбираем операцию, затем её аргументы. Каждый выбор обновляет GRU.
            allowed_ops = np.ones((batch_size, len(OPS)), dtype=bool)
            allowed_ops[:, OPS.index("STOP")] = [step >= count for count in output_counts]
            allowed_ops[:, OPS.index("SCALE")] = parameter_mask.any(axis=1)
            operations = [OPS[i] for i in choose(OPERATION, allowed_ops, active, target_ops)]
            active = active & np.asarray([op != "STOP" for op in operations])
            if not active.any():
                break

            first_mask = self._first_argument_mask(sources, operations, nodes, depends_on_weights)
            first_args = choose(FIRST_ARGUMENT, first_mask, active, target_first)
            binary = active & np.asarray([op in BINARY for op in operations])
            second_args = [-1] * batch_size
            if binary.any():
                second_mask = self._second_argument_mask(
                    sources, parameter_mask, operations, first_args, nodes, depends_on_weights
                )
                chosen = choose(SECOND_ARGUMENT, second_mask, binary, target_second)
                second_args = [arg if used else -1 for arg, used in zip(chosen, binary)]

            # 4. Записываем готовую вершину. На следующем шаге её увидит U-Net.
            for row in np.flatnonzero(active):
                op, first, second = operations[row], first_args[row], second_args[row]
                nodes[row].append((op, first, second))
                if self.graph_encoder is not None:
                    prefix[row, step] = (OP_IDS[op], first, second)
                uses_weights = depends_on_weights[row]
                uses_weights.append(op == "SCALE" or uses_weights[first]
                                    or (second >= NODE_START and uses_weights[second]))

        graphs = []
        for graph_nodes, output_count in zip(nodes, output_counts):
            end = NODE_START + len(graph_nodes)
            roots = tuple(range(end - output_count, end))
            graphs.append(Graph(tuple(graph_nodes), roots))
        return DecodedGraphs(graphs, log_prob, entropy / action_count.clamp_min(1), action_count)

    def _choose_action(self, head, state, mask, active, target, greedy, temperature):
        """Выбирает эталонный, жадный или сэмплированный токен одной головы."""
        device = state.device
        active_tensor = torch.as_tensor(active, device=device)

        # Остановленным строкам оставляем фиктивный токен с нулевым вкладом.
        mask[~active, 0] = True
        head_state = self.gru(self.roles.weight[head].expand(len(state), -1), state)
        logits = self.heads[head](head_state)
        logits = (logits / temperature).masked_fill(~torch.as_tensor(mask, device=device), -torch.inf)
        distribution = Categorical(logits=logits)

        if target is not None:
            target = np.where(active, target, 0)
            if np.any((target < 0) | (target >= mask.shape[1])) or not mask[np.arange(len(state)), target].all():
                raise ValueError(f"Эталонное действие не разрешено, голова {head}")
            token = torch.as_tensor(target, device=device)
        elif greedy:
            token = logits.argmax(dim=-1)
        else:
            token = distribution.sample()

        log_prob = torch.where(active_tensor, distribution.log_prob(token), 0.)
        entropy = torch.where(active_tensor, distribution.entropy(), 0.)
        token_id = token if head == OPERATION else token + len(OPS)
        new_state = torch.where(active_tensor[:, None], self.gru(self.tokens(token_id), head_state), state)
        return token.tolist(), new_state, log_prob, entropy

    def _first_argument_mask(self, sources, operations, nodes, depends_on_weights):
        allowed = sources.copy()
        for row, operation in enumerate(operations):
            next_node = NODE_START + len(nodes[row])
            allowed[row, NODE_START:next_node] = True
            if operation in {"LOG", "SQUARE", "SIN", "SCALE"}:
                allowed[row, :next_node] &= ~np.asarray(depends_on_weights[row])
            if operation == "LOG":
                allowed[row, len(INPUTS)] = False  # log(0)
        return allowed

    def _second_argument_mask(self, sources, parameters, operations, first_args, nodes, depends_on_weights):
        allowed = sources.copy()
        for row, operation in enumerate(operations):
            if operation == "SCALE":
                allowed[row] = False
                allowed[row, WEIGHT_START:NODE_START] = parameters[row]
                continue

            next_node = NODE_START + len(nodes[row])
            allowed[row, NODE_START:next_node] = True
            weight_dependency = np.asarray(depends_on_weights[row])
            if operation == "DIV" or (operation == "MUL" and weight_dependency[first_args[row]]):
                allowed[row, :next_node] &= ~weight_dependency
            if operation == "DIV":
                allowed[row, len(INPUTS)] = False  # Явный ноль в знаменателе.
        return allowed

    def _check_references(self, references):
        for graph in references:
            length, outputs = len(graph.nodes), len(graph.roots)
            if not outputs or not outputs <= length < self.max_ops:
                raise ValueError("MAX_OPS должен оставлять место для эталонного STOP")
            end = NODE_START + length
            if graph.roots != tuple(range(end - outputs, end)):
                raise ValueError("Эталонные выходы должны быть последними вершинами")

    def decode(self, context, output_counts, *, input_mask, parameter_mask, greedy=False, temperature=1.):
        """Сохраняет интерфейс для ноутбуков проверки и скриптов вывода."""
        result = self.build_graphs(
            context, output_counts, input_mask=input_mask, parameter_mask=parameter_mask,
            greedy=greedy, temperature=temperature,
        )
        return result.graphs, result.log_prob, result.entropy

    def teacher_forcing(self, context, references, *, input_mask, parameter_mask):
        """Возвращает суммы log p и числа эталонных действий."""
        result = self.build_graphs(
            context, [len(graph.roots) for graph in references],
            input_mask=input_mask, parameter_mask=parameter_mask, references=references,
        )
        return result.log_prob, result.action_count
