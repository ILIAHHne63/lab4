"""Fit coefficients by least squares and score accuracy, size and robustness."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from lab4_core.losses.rl.kl import gaussian_kl
from lab4_core.network.graph import Graph, INPUTS, NODE_START, graph_distance


@dataclass(frozen=True)
class Fit:
    weights: np.ndarray
    covariance: np.ndarray
    identifiable: np.ndarray
    ids: tuple


def fit_graph(graph, x, y, *, require_identifiable=False):
    design, reason = graph.design_result(x)
    if reason:
        return None, reason
    offset, features, active = design
    if not active:
        return Fit(np.empty(0), np.empty((0, 0)), np.empty(0, dtype=bool), ()), None

    target = (y - offset).ravel()
    matrix = features.reshape(target.size, len(active))
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        return None, "Нечисловой дизайн МНК"
    with np.errstate(over="ignore"):
        scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-15)
    u, singular, vh = np.linalg.svd(matrix / scale, full_matrices=False)
    keep = singular > 1e-8 * singular[0]
    if require_identifiable and keep.sum() < len(active):
        return None, "Активные параметры не определяются раздельно на train"

    basis = vh[keep].T
    weights = (basis @ ((u[:, keep].T @ target) / singular[keep])) / scale
    residual = target - matrix @ weights
    variance = np.dot(residual, residual) / max(1, len(target) - keep.sum())
    variance = max(variance, 1e-12 * max(float(np.mean(y ** 2)), 1e-12))
    scaled_basis = (basis / singular[keep]) / scale[:, None]
    covariance = variance * scaled_basis @ scaled_basis.T
    identifiable = np.sum(basis ** 2, axis=1) > 1 - 1e-8
    return Fit(weights, covariance, identifiable, tuple(active)), None


def predict(graph, x, fit):
    design, reason = graph.design_result(x)
    if reason:
        return None, reason
    offset, features, _ = design
    return offset + features @ fit.weights, None


class Evaluator:
    def __init__(self, case, weights, kl_rows, invalid_penalty):
        self.case = case
        self.weights = weights
        self.invalid_penalty = invalid_penalty
        x, y = case["splits"]["train"]
        count = min(kl_rows, len(x))
        frames = case["frames"]
        if frames is not None:
            count = int(np.searchsorted(frames, frames[count - 1], side="right"))
        self.window = (x[:count], y[:count])
        self.zeroed = x[:count].copy()
        self.zeroed[:, case["zero_columns"]] = 0.
        self.energy = max(float(np.mean(y ** 2)), 1e-12)
        self.cache = {}

    def kl_pair(self, graph):
        if not self.case["zero_columns"]:
            return None, "Для этой задачи интервенция не задана"
        x, y = self.window
        original, reason = fit_graph(graph, x, y)
        if reason:
            return None, reason
        changed, reason = fit_graph(graph, self.zeroed, y)
        if reason:
            return None, reason
        return (original, changed), None

    def quality(self, graph):
        x, y = self.case["splits"]["train"]
        xv, yv = self.case["splits"]["validation"]
        fit, reason = fit_graph(graph, x, y, require_identifiable=True)
        if reason:
            return None, reason
        yhat, reason = predict(graph, xv, fit)
        if reason:
            return None, reason
        mse = float(np.mean((yhat - yv) ** 2))
        if not np.isfinite(mse):
            return None, "Неконечная ошибка прогноза"
        adjacency, _ = graph.matrix(self.case["outputs"])
        zero_prediction = bool(np.all(np.abs(yhat) <= 1e-10))
        return (fit, mse, int(adjacency.sum()), zero_prediction), None

    def zero_baseline(self):
        count = len(self.case["outputs"])
        nodes = (("ID", len(INPUTS), -1),) * count
        roots = tuple(range(NODE_START, NODE_START + count))
        return self.evaluate(Graph(nodes, roots))

    def evaluate(self, graph, *, use_reference=True):
        key = graph, use_reference
        if key in self.cache:
            return self.cache[key]

        start = perf_counter()
        score = self.score(graph, use_reference)
        score["seconds"] = perf_counter() - start
        if len(self.cache) >= 512:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = score
        return score

    def invalid(self, reason, kl_seconds=0.):
        return dict(valid=False, J=self.invalid_penalty, reason=reason, kl_seconds=kl_seconds)

    def score(self, graph, use_reference):
        quality, reason = self.quality(graph)
        if reason:
            return self.invalid(reason)

        fit, mse, edges, zero_prediction = quality
        accuracy_weight, edge_weight, kl_weight, graph_weight = self.weights
        kl = None
        kl_seconds = 0.
        if kl_weight and fit.ids and self.case["zero_columns"]:
            start = perf_counter()
            pair, reason = self.kl_pair(graph)
            kl = gaussian_kl(*pair) if pair else None
            kl_seconds = perf_counter() - start
            if kl is None:
                return self.invalid(reason or "Нет общей определимой KL после интервенции", kl_seconds)

        distance = None
        if use_reference and graph_weight:
            distance = graph_distance(graph, self.case["reference"])
        nmse = mse / self.energy
        objective = (accuracy_weight * nmse + edge_weight * edges
                     + kl_weight * (kl or 0.) + graph_weight * (distance or 0.))
        if not np.isfinite(objective) or objective > 1e12:
            return self.invalid("Неконечный или численно чрезмерный J", kl_seconds)
        return dict(valid=True, J=objective, mse=mse, nmse=nmse, edges=edges, kl=kl,
                    zero_prediction=zero_prediction,
                    graph_distance=distance, fit=fit, kl_seconds=kl_seconds)


def score_candidates(graphs, evaluators, candidates):
    """Оценивает сгенерированные графы в порядке задач."""
    scores = []
    kl_seconds = 0.
    for i, evaluator in enumerate(evaluators):
        task_graphs = graphs[i * candidates:(i + 1) * candidates]
        for graph in task_graphs:
            cached = (graph, True) in evaluator.cache
            score = evaluator.evaluate(graph)
            if not cached:
                kl_seconds += score["kl_seconds"]
            scores.append(score)
    return scores, kl_seconds
