"""Score a completed graph on one fixed interval before and after zeroing inputs."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from lab4.graph import Graph, INPUTS, NODE_START, graph_distance


@dataclass(frozen=True)
class Fit:
    weights: np.ndarray
    covariance: np.ndarray
    identifiable: np.ndarray
    ids: tuple


def fit_graph(graph, x, y, *, require_identifiable=False):
    offset, features, active = graph.design(x)
    target = (y - offset).ravel()
    a = features.reshape(target.size, len(active))
    if not active:
        return Fit(np.empty(0), np.empty((0, 0)), np.empty(0, dtype=bool), ())
    scale = np.maximum(np.linalg.norm(a, axis=0), 1e-15)
    u, s, vh = np.linalg.svd(a / scale, full_matrices=False)
    keep = s > 1e-8 * s[0]
    if require_identifiable and keep.sum() < len(active):
        raise ValueError("Активные параметры не определяются раздельно на train")
    basis = vh[keep].T
    weights = (basis @ ((u[:, keep].T @ target) / s[keep])) / scale
    residual = target - a @ weights
    variance = np.dot(residual, residual) / max(1, len(target) - keep.sum())
    variance = max(variance, 1e-12 * max(float(np.mean(y ** 2)), 1e-12))
    scaled_basis = (basis / s[keep]) / scale[:, None]
    covariance = variance * scaled_basis @ scaled_basis.T
    identifiable = np.sum(basis ** 2, axis=1) > 1 - 1e-8
    return Fit(weights, covariance, identifiable, tuple(active))


def predict(graph, x, fit):
    offset, features, ids = graph.design(x)
    if tuple(ids) != fit.ids:
        raise ValueError("Слоты параметров не совпадают")
    return offset + features @ fit.weights


def identifiable_ids(fit):
    return {i for i, flag in zip(fit.ids, fit.identifiable) if flag}


def gaussian_kl(original, changed, ids=None):
    common = identifiable_ids(original) & identifiable_ids(changed)
    if ids is not None:
        common &= set(ids)
    if not common:
        return None
    order = sorted(common)
    a = [original.ids.index(i) for i in order]
    b = [changed.ids.index(i) for i in order]
    p, q = original.covariance[np.ix_(a, a)], changed.covariance[np.ix_(b, b)]
    chol_p, chol_q = np.linalg.cholesky(p), np.linalg.cholesky(q)
    delta = original.weights[a] - changed.weights[b]
    ratio = np.linalg.solve(chol_q, chol_p)
    shift = np.linalg.solve(chol_q, delta)
    log_det_ratio = 2 * (np.log(np.diag(chol_q)).sum() - np.log(np.diag(chol_p)).sum())
    value = 0.5 * (np.sum(ratio ** 2) + shift @ shift - len(order) + log_det_ratio)
    return float(max(0., value))


class Evaluator:
    def __init__(self, case, weights, kl_rows, invalid_penalty):
        self.case = case
        self.weights = weights
        self.invalid_penalty = invalid_penalty
        x, y = case["splits"]["train"]
        count = min(kl_rows, len(x))
        if case["frames"] is not None:
            # The table is sorted by frame. Keep complete frames up to the cutoff.
            last = case["frames"][count - 1]
            count = int(np.searchsorted(case["frames"], last, side="right"))
        self.window = (x[:count], y[:count])
        self.zeroed = self.window[0].copy()
        self.zeroed[:, case["zero_columns"]] = 0.
        self.energy = max(float(np.mean(y ** 2)), 1e-12)
        self.cache = {}

    def kl_pair(self, graph):
        x, y = self.window
        return fit_graph(graph, x, y), fit_graph(graph, self.zeroed, y)

    def quality(self, graph):
        x, y = self.case["splits"]["train"]
        xv, yv = self.case["splits"]["validation"]
        fit = fit_graph(graph, x, y, require_identifiable=True)
        mse = float(np.mean((predict(graph, xv, fit) - yv) ** 2))
        if not np.isfinite(mse):
            raise ValueError("Неконечная ошибка прогноза")
        z, _ = graph.matrix(self.case["outputs"])
        return fit, mse, int(z.sum())

    def evaluate(self, graph, *, use_reference=True):
        key = graph, use_reference
        if key in self.cache:
            return self.cache[key]
        started = perf_counter()
        kl_seconds = 0.
        try:
            fit, mse, edges = self.quality(graph)
            kl = None
            if self.weights[2] and fit.ids:
                tick = perf_counter()
                try:
                    kl = gaussian_kl(*self.kl_pair(graph))
                finally:
                    kl_seconds = perf_counter() - tick
                if kl is None or not np.isfinite(kl):
                    raise ValueError("Нет общей определимой KL после интервенции")
            distance = graph_distance(graph, self.case["reference"]) if use_reference and self.weights[3] else None
            terms = (mse / self.energy, edges, kl or 0., distance or 0.)
            j = float(np.dot(self.weights, terms))
            if not np.isfinite(j) or j > 1e12:
                raise ValueError("Неконечный или численно чрезмерный J")
            result = dict(valid=True, J=j, mse=mse, nmse=terms[0], edges=edges,
                          kl=kl, graph_distance=distance, fit=fit)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            result = dict(valid=False, J=self.invalid_penalty, reason=str(e))
        result.update(seconds=perf_counter() - started, kl_seconds=kl_seconds)
        if len(self.cache) >= 512:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = result
        return result


def audit_removals(evaluator, graph, mse_tolerance=0.02, kl_tolerance=0.05):
    """Compare additive branch removals on matched coefficients, independently of training."""
    _, base_mse, base_edges = evaluator.quality(graph)
    before = evaluator.kl_pair(graph)
    lam_mse, lam_edges, lam_kl, _ = evaluator.weights
    rows = []
    for i, (op, _, _) in enumerate(graph.nodes, NODE_START):
        if op not in {"ADD", "SUB"} or i not in graph.live():
            continue
        for retain in (0, 1):
            row = dict(node=f"n{i - NODE_START + 1}", removed_port=2 - retain)
            try:
                small = graph.bypass_additive_branch(i, retain)
                _, mse, edges = evaluator.quality(small)
                after = evaluator.kl_pair(small)
                common = set.intersection(*(identifiable_ids(f) for f in (*before, *after)))
                old_kl = gaussian_kl(*before, common)
                new_kl = gaussian_kl(*after, common)
                delta_mse = mse - base_mse
                delta_kl = None if old_kl is None else new_kl - old_kl
                delta_j = None if delta_kl is None else (
                    lam_mse * delta_mse / evaluator.energy + lam_edges * (edges - base_edges)
                    + lam_kl * delta_kl
                )
                decision = "неопределённо"
                if delta_j is not None:
                    eligible = (edges < base_edges and delta_j <= 0
                                and delta_mse <= mse_tolerance * max(base_mse, 1e-12)
                                and delta_kl <= kl_tolerance)
                    decision = "можно убрать" if eligible else "сохранить"
                row.update(delta_mse=delta_mse, delta_kl=delta_kl, delta_edges=edges-base_edges,
                           delta_J=delta_j, common_slots=sorted(common), decision=decision)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
                row.update(decision="неопределённо", reason=str(e))
            rows.append(row)
    return rows
