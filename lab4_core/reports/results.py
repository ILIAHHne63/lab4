"""Save the generated graphs and evaluate the final prediction."""

from dataclasses import asdict
import json

import matplotlib.pyplot as plt
import numpy as np

from lab4_core.network.graph import Graph, graph_distance
from lab4_core.reports.figures import draw_matrix
from lab4_core.reports.audit import audit_removals
from lab4_core.losses.rl.graph_loss import fit_graph, predict


def save_snapshot(directory, step, graphs, cases, evaluators):
    rows = []
    for graph, case, evaluator in zip(graphs, cases, evaluators, strict=True):
        names = case["parameter_names"]
        matrix, labels = graph.matrix(case["outputs"], live_only=False, parameter_names=names)
        score = evaluator.evaluate(graph)
        fitted = dict(zip(score["fit"].ids, score["fit"].weights.tolist())) if score["valid"] else {}
        metrics = {k: score.get(k) for k in ("valid", "mse", "kl", "edges", "reason")}
        metrics["edges"] = int(graph.matrix(case["outputs"])[0].sum())
        metrics["J"] = score["J"] if score["valid"] else None
        rows.append(dict(case=case["name"], graph=asdict(graph), labels=labels,
                         adjacency=matrix.tolist(), metrics=metrics,
                         formulas=graph.formulas(case["outputs"], fitted, parameter_names=names),
                         structure_distance=graph_distance(graph, case["reference"])))
    (directory / f"step_{step:06d}.json").write_text(
        json.dumps(dict(step=step, cases=rows), indent=2, ensure_ascii=False)
    )


def save_results(directory, cases, graphs, evaluators, *, alternatives=None):
    reports = []
    alternatives = alternatives or {}
    for case, graph, evaluator in zip(cases, graphs, evaluators):
        save_adjacency(directory, case, graph)
        report = test_report(directory, case, graph)
        report["case"] = case["name"]
        report["graph"] = asdict(graph)
        report["structure_distance"] = graph_distance(graph, case["reference"])
        report["stages"] = graph_stages(case, graph)
        if case["name"] in alternatives:
            candidate, validation_mse = alternatives[case["name"]]
            reranked = test_report(directory, case, candidate, save_plot=False)
            reranked.update(graph=asdict(candidate), validation_mse=validation_mse,
                            structure_distance=graph_distance(candidate, case["reference"]))
            report["validation_search"] = reranked
        if "test_mse" in report:
            audit, reason = audit_removals(evaluator, graph)
            if reason:
                report["audit_reason"] = reason
            else:
                report["deletion_audit"] = audit
        reports.append(report)
    (directory / "predictions.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    return reports


def save_adjacency(directory, case, graph):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    options = dict(measured=case["inputs"], parameter_names=case["parameter_names"])
    reference, ref_labels = draw_matrix(
        axes[0], case["reference"], case["outputs"], "Эталонная смежность", **options
    )
    prediction, pred_labels = draw_matrix(
        axes[1], graph, case["outputs"], "Смежность прогноза", **options
    )
    name = case["name"]
    fig.savefig(directory / f"{name}_adjacency.png", dpi=140)
    plt.close(fig)
    np.savez(directory / f"{name}_adjacency.npz", reference=reference, prediction=prediction,
             reference_labels=ref_labels, prediction_labels=pred_labels)


def graph_stages(case, graph):
    stages = []
    for step in range(len(graph.nodes) + 1):
        roots = graph.roots if step == len(graph.nodes) else ()
        partial = Graph(graph.nodes[:step], roots)
        outputs = case["outputs"] if roots else ()
        adjacency, labels = partial.matrix(
            outputs, live_only=False, parameter_names=case["parameter_names"]
        )
        stages.append(dict(step=step, labels=labels, adjacency=adjacency.tolist()))
    return stages


def test_report(directory, case, graph, *, save_plot=True):
    x, y = case["splits"]["train"]
    xt, yt = case["splits"]["test"]
    fit, reason = fit_graph(graph, x, y, require_identifiable=True)
    if reason:
        return dict(test_reason=reason)
    yhat, reason = predict(graph, xt, fit)
    if reason:
        return dict(test_reason=reason)
    mse = float(np.mean((yhat - yt) ** 2))
    if not np.isfinite(mse):
        return dict(test_reason="Неконечная ошибка на test")

    outputs = case["outputs"]
    names = case["parameter_names"]
    weights = dict(zip(fit.ids, fit.weights.tolist()))
    if save_plot:
        path = directory / (case["name"] + "_test.png")
        save_test_plot(path, outputs, yt, yhat)
    return dict(weights={names[i]: value for i, value in weights.items()},
                formulas=graph.formulas(outputs, weights, parameter_names=names),
                test_mse=mse)


def save_test_plot(path, outputs, observed, predicted):
    fig, axes = plt.subplots(1, len(outputs), figsize=(9, 3.8), squeeze=False, layout="constrained")
    for i, (name, ax) in enumerate(zip(outputs, axes[0])):
        y, yhat = observed[:, i], predicted[:, i]
        ax.scatter(y, yhat, s=8, alpha=.4)
        low, high = min(y.min(), yhat.min()), max(y.max(), yhat.max())
        ax.plot([low, high], [low, high], color="tab:orange")
        ax.set(xlabel="Наблюдение", ylabel="Прогноз", title=name)
    fig.savefig(path, dpi=140)
    plt.close(fig)
