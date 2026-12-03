"""Check whether removing one additive branch improves the final graph."""

from lab4_core.network.graph import NODE_START
from lab4_core.losses.rl.kl import gaussian_kl, identifiable_ids


def audit_removals(evaluator, graph, mse_tolerance=0.02, kl_tolerance=0.05):
    quality, reason = evaluator.quality(graph)
    if reason:
        return [], reason
    _, base_mse, base_edges, _ = quality
    before, reason = evaluator.kl_pair(graph)
    if reason:
        return [], reason

    rows = []
    active = graph.live()
    for node, (operation, _, _) in enumerate(graph.nodes, NODE_START):
        if node not in active or operation not in {"ADD", "SUB"}:
            continue
        for retain in (0, 1):
            smaller = graph.bypass_additive_branch(node, retain)
            row = compare_removal(
                evaluator, smaller, before, base_mse, base_edges, mse_tolerance, kl_tolerance
            )
            rows.append(dict(node=f"n{node - NODE_START + 1}", removed_port=2 - retain, **row))
    return rows, None


def compare_removal(evaluator, graph, before, base_mse, base_edges, mse_tolerance, kl_tolerance):
    quality, reason = evaluator.quality(graph)
    if reason:
        return dict(decision="неопределённо", reason=reason)
    _, mse, edges, _ = quality
    after, reason = evaluator.kl_pair(graph)
    if reason:
        return dict(decision="неопределённо", reason=reason)

    common = set.intersection(*(identifiable_ids(fit) for fit in (*before, *after)))
    old_kl = gaussian_kl(*before, common)
    new_kl = gaussian_kl(*after, common)
    delta_mse = mse - base_mse
    delta_edges = edges - base_edges
    result = dict(delta_mse=delta_mse, delta_edges=delta_edges, common_slots=sorted(common))
    if old_kl is None or new_kl is None:
        return dict(**result, delta_kl=None, delta_J=None, decision="неопределённо")

    delta_kl = new_kl - old_kl
    accuracy_weight, edge_weight, kl_weight, _ = evaluator.weights
    delta_j = (accuracy_weight * delta_mse / evaluator.energy
               + edge_weight * delta_edges + kl_weight * delta_kl)
    eligible = (delta_edges < 0 and delta_j <= 0
                and delta_mse <= mse_tolerance * max(base_mse, 1e-12)
                and delta_kl <= kl_tolerance)
    return dict(**result, delta_kl=delta_kl, delta_J=delta_j,
                decision="можно убрать" if eligible else "сохранить")
