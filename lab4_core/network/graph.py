"""Typed, executable DAGs for the Lab 4 pilot."""

from dataclasses import dataclass
from hashlib import blake2b
import numpy as np


INPUTS = (
    "u", "v", "u_x", "u_y", "v_x", "v_y", "u_xx", "u_yy", "v_xx", "v_yy",
    "p_x", "p_y", "x", "y", "q", "q_t",
    "omega_adv", "omega_lap", "curl_force",
    "adv_x", "adv_y", "adv_z", "p_z", "lap_u", "lap_v", "lap_w",
    "em_real", "em_imag", "curl_h", "curl_e",
    "omega_tau", "omega_scaled",
    "yeoh_1", "yeoh_2", "yeoh_3",
    "wave_xx", "wave_yy", "wave_zz", "mode_rate", "mode_lap",
    "bulk", "flux_x", "flux_y", "mass_div", "momentum_x_div",
    "momentum_y_div", "energy_div", "rho", "momentum_x", "momentum_y", "energy",
    "vort_adv_x", "vort_adv_y", "vort_adv_z", "vort_stretch_x", "vort_stretch_y",
    "vort_stretch_z", "vort_lap_x", "vort_lap_y", "vort_lap_z",
)
OUTPUTS = (
    "u_t", "v_t", "f", "g", "q_tt", "omega_t", "w_t", "em_lap_real",
    "em_lap_imag", "e_t", "h_t", "z_re", "z_im", "stress", "wave_tt",
    "mode_tt", "acoustic_tt", "rho_t", "momentum_x_t", "momentum_y_t",
    "energy_t", "pressure",
    "omega_x_t", "omega_y_t", "omega_z_t",
)
COLUMNS = INPUTS + OUTPUTS
CONSTANTS = ("0", "1")
PARAMETERS = tuple(f"w{i}" for i in range(5))
SOURCES = INPUTS + CONSTANTS + PARAMETERS
WEIGHT_START = len(INPUTS) + len(CONSTANTS)
NODE_START = len(SOURCES)
OPS = ("ADD", "SUB", "MUL", "DIV", "LOG", "SQUARE", "NEG", "ID", "SCALE", "SIN", "STOP")
BINARY = {"ADD", "SUB", "MUL", "DIV", "SCALE"}


def parameter_labels(names):
    return tuple(names) + PARAMETERS[len(names):]


@dataclass(frozen=True)
class Graph:
    nodes: tuple
    roots: tuple

    def live(self):
        live = set()
        stack = list(self.roots)
        while stack:
            i = stack.pop()
            if i in live:
                continue
            live.add(i)
            if i >= NODE_START:
                _, a, b = self.nodes[i - NODE_START]
                stack.append(a)
                if b >= 0:
                    stack.append(b)
        return live

    def matrix(self, output_names, *, live_only=True, parameter_names=()):
        """Rows receive edges from columns. The last rows are the named outputs."""
        live = self.live() if live_only else set(range(NODE_START + len(self.nodes)))
        ids = sorted(live)
        sources = SOURCES[:WEIGHT_START] + parameter_labels(parameter_names)
        labels = [sources[i] if i < NODE_START else
                  f"n{i - NODE_START + 1} {self.nodes[i - NODE_START][0]}" for i in ids]
        lookup = {i: j for j, i in enumerate(ids)}
        z = np.zeros((len(ids) + len(output_names),) * 2, dtype=np.uint8)
        for i in ids:
            if i >= NODE_START:
                _, a, b = self.nodes[i - NODE_START]
                z[lookup[i], lookup[a]] = 1
                if b >= 0:
                    z[lookup[i], lookup[b]] = 1
        for j, root in enumerate(self.roots):
            z[len(ids) + j, lookup[root]] = 1
        return z, labels + list(output_names)

    def coefficient_ids(self):
        return sorted(i - WEIGHT_START for i in self.live() if WEIGHT_START <= i < NODE_START)

    def formulas(self, output_names, weights=None, *, parameter_names=()):
        params = parameter_labels(parameter_names)
        expr = dict(enumerate(SOURCES[:WEIGHT_START] + params))
        for i, value in (weights or {}).items():
            expr[WEIGHT_START + i] = f"{params[i]}({value:.5g})"
        for i, (op, a, b) in enumerate(self.nodes, NODE_START):
            x, y = expr[a], expr.get(b)
            if op in {"ADD", "SUB", "MUL", "DIV", "SCALE"}:
                symbol = dict(ADD="+", SUB="−", MUL="×", DIV="/", SCALE="×")[op]
                expr[i] = f"({x} {symbol} {y})"
            else:
                expr[i] = dict(ID=x, NEG=f"−({x})", LOG=f"log({x})",
                               SQUARE=f"({x})²", SIN=f"sin({x})")[op]
            if len(expr[i]) > 360:
                expr[i] = f"{expr[i][:340]}…"
        return [f"{name} = {expr[root]}" for name, root in zip(output_names, self.roots)]

    def design_result(self, table):
        """Return the linear design or the reason this graph cannot be evaluated."""
        live = self.live()
        columns = table[:, :len(INPUTS)]
        for i in live & set(range(len(INPUTS))):
            if not np.isfinite(columns[:, i]).all():
                return None, f"Недоступный вход {INPUTS[i]}"
        weights = self.coefficient_ids()
        k = len(weights)
        values = {i: columns[:, i, None] for i in live if i < len(INPUTS)}
        values[len(INPUTS)] = np.zeros((len(table), 1))
        values[len(INPUTS) + 1] = np.ones((len(table), 1))
        for j, w in enumerate(weights, 1):
            values[WEIGHT_START + w] = np.eye(k + 1)[j][None, :]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for i, (op, a, b) in enumerate(self.nodes, NODE_START):
                if i not in live:
                    continue
                x, y = values[a], values.get(b)
                if op == "ADD":
                    z = x + y
                elif op == "SUB":
                    z = x - y
                elif op in {"MUL", "SCALE"}:
                    z = x * y
                elif op == "DIV":
                    if np.any(np.abs(y) < 1e-10):
                        return None, "Деление на малое число"
                    z = x / y
                elif op == "LOG":
                    if np.any(x <= 0):
                        return None, "LOG вне области определения"
                    z = np.log(x)
                elif op == "SQUARE":
                    z = x ** 2
                elif op == "SIN":
                    z = np.sin(x)
                elif op == "NEG":
                    z = -x
                else:
                    z = x
                if not np.isfinite(z).all():
                    return None, "Нечисловой результат графа"
                values[i] = z
        stacked = np.stack([np.broadcast_to(values[r], (len(table), k + 1)) for r in self.roots], axis=1)
        design = stacked[..., 0], stacked[..., 1:] - stacked[..., :1], weights
        return design, None

    def design(self, table):
        """Design for a known reference graph during data preparation."""
        design, reason = self.design_result(table)
        if reason:
            raise ValueError(reason)
        return design

    def bypass_additive_branch(self, node, retain):
        """Replace one ADD or SUB by its retained left or right argument."""
        op, a, b = self.nodes[node - NODE_START]
        if op not in {"ADD", "SUB"} or retain not in (0, 1):
            raise ValueError("Expected an additive operation and a valid port")
        keep = (a, b)[retain]
        replacement = ("NEG" if op == "SUB" and retain == 1 else "ID", keep, -1)
        nodes = list(self.nodes)
        nodes[node - NODE_START] = replacement
        return Graph(tuple(nodes), self.roots)

    def signature_edges(self):
        """Compare labelled expression DAGs independently of construction order."""
        live = self.live()
        sig = dict(enumerate(SOURCES))
        edges = set()
        for i, (op, a, b) in enumerate(self.nodes, NODE_START):
            if i not in live:
                continue
            args = [sig[a]] + ([sig[b]] if b >= 0 else [])
            if op == "ID":
                sig[i] = args[0]
                continue
            if op in {"ADD", "MUL"}:
                args.sort()
            sig[i] = blake2b(repr((op, *args)).encode(), digest_size=16).hexdigest()
            edges.update((arg, sig[i], port) for port, arg in enumerate(args))
        edges.update((sig[root], ("output", j), 0) for j, root in enumerate(self.roots))
        return edges


def graph_distance(graph, reference):
    """Normalized symmetric difference with named parameter identity."""
    target = reference.signature_edges()
    actual = graph.signature_edges()
    return len(actual ^ target) / max(1, len(actual | target))
