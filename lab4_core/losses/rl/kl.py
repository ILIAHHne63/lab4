"""KL между гауссовыми оценками до и после зануления входов."""

import numpy as np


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
    p = original.covariance[np.ix_(a, a)]
    q = changed.covariance[np.ix_(b, b)]
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        return None
    original_eigenvalues = np.linalg.eigvalsh(p)
    eigenvalues, basis = np.linalg.eigh(q)
    if np.any(original_eigenvalues <= 0) or np.any(eigenvalues <= 0):
        return None

    delta = basis.T @ (original.weights[a] - changed.weights[b])
    trace = np.sum(np.diag(basis.T @ p @ basis) / eigenvalues)
    shift = np.sum(delta**2 / eigenvalues)
    log_ratio = np.log(eigenvalues).sum() - np.log(original_eigenvalues).sum()
    value = 0.5 * (trace + shift - len(order) + log_ratio)
    return float(max(0., value)) if np.isfinite(value) else None
