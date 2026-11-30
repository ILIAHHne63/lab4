"""Batch preparation, supervised and REINFORCE updates, and visual reports."""

from dataclasses import asdict
import io
import json
from time import perf_counter

import numpy as np
import torch
from scipy.stats import rankdata

from lab4.graph import INPUTS, OUTPUTS, PARAMETERS, NODE_START, Graph, graph_distance
from lab4.model import table_tensor
from lab4.objective import audit_removals, fit_graph, predict


def read_cases(blob, metadata):
    cases = []
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        for meta in metadata:
            name = meta["name"]
            nodes, roots = meta["graph"]["nodes"], meta["graph"]["roots"]
            cases.append(dict(
                **{k: v for k, v in meta.items() if k != "graph"},
                reference=Graph(tuple(map(tuple, nodes)), tuple(roots)),
                splits={s: (archive[f"{name}_{s}_x"], archive[f"{name}_{s}_y"])
                        for s in ("train", "validation", "test")},
                frames=archive[f"{name}_frames"] if f"{name}_frames" in archive else None,
            ))
    return cases


def contexts(cases, count, rng=None):
    batch = []
    for case in cases:
        x, y = case["splits"]["train"]
        if count > len(x) or count < 4 or count % 4:
            raise ValueError("CONTEXT_ROWS должен быть кратен 4 и помещаться в train каждой задачи")
        if case["frames"] is not None:
            starts = np.flatnonzero(np.r_[True, case["frames"][1:] != case["frames"][:-1]])
            starts = starts[starts <= len(x) - count]
            start = 0 if rng is None else rng.choice(starts)
            rows = np.arange(start, start + count)
        else:
            rows = np.arange(count) if rng is None else rng.choice(len(x), count, replace=False)
        outputs = [OUTPUTS.index(name) for name in case["outputs"]]
        batch.append(table_tensor(x, y, rows, outputs))
    return np.stack(batch)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def source_masks(cases, repeats=1):
    """Derive both masks from experiment metadata, independent of target edges."""
    inputs = [[name in case["inputs"] for name in INPUTS] for case in cases]
    parameters = [[i < len(case["parameter_names"]) for i in range(len(PARAMETERS))]
                  for case in cases]
    return dict(input_mask=np.repeat(inputs, repeats, axis=0),
                parameter_mask=np.repeat(parameters, repeats, axis=0))


def reinforce_batch(policy, context, cases, evaluators, candidates,
                    entropy_weight, device, reward_mode):
    started = perf_counter()
    graph_batch, logp, entropy = policy.decode(
        context.repeat_interleave(candidates, dim=0),
        [len(case["outputs"]) for case in cases for _ in range(candidates)],
        **source_masks(cases, candidates),
    )
    synchronize(device)
    decoded = perf_counter()
    scores = []
    kl_seconds = 0.
    for n, evaluator in enumerate(evaluators):
        subset = graph_batch[n * candidates:(n + 1) * candidates]
        for graph in subset:
            key = graph, True
            cached = key in evaluator.cache
            score = evaluator.evaluate(graph)
            if not cached:
                kl_seconds += score["kl_seconds"]
            scores.append(score)
    evaluated = perf_counter()
    objectives = np.asarray([s["J"] for s in scores]).reshape(len(cases), candidates)
    if reward_mode == "rank":
        valid_mask = np.asarray([s["valid"] for s in scores]).reshape(objectives.shape)
        ranks = rankdata(np.where(valid_mask, objectives, np.inf), axis=1)
        utilities = 1 - 2 * (ranks - 1) / (candidates - 1)
    elif reward_mode == "raw":
        utilities = -objectives
    else:
        raise ValueError("REWARD_MODE должен быть raw или rank")
    rewards = torch.as_tensor(utilities, device=device, dtype=logp.dtype)
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (candidates - 1)
    advantage = (rewards - baseline).flatten()
    policy_loss = -(advantage * logp).mean() - entropy_weight * entropy.mean()
    valid = [score for score in scores if score["valid"]]
    valid_j = [score["J"] for score in valid]
    metrics = dict(
        J=float(np.mean(valid_j)) if valid_j else None,
        J_median=float(np.median(valid_j)) if valid_j else None,
        valid=len(valid), count=len(scores), policy_loss=float(policy_loss.detach()),
        decode_s=decoded-started, evaluate_s=evaluated-decoded, kl_s=kl_seconds,
    )
    return policy_loss, metrics


def update(policy, optimizer, cases, evaluators, rng, context_rows, candidates,
           entropy_weight, device, reward_mode="raw", *, lambda_ce=0., lambda_rl=1.):
    if (not np.isfinite([lambda_ce, lambda_rl]).all() or min(lambda_ce, lambda_rl) < 0
            or lambda_ce + lambda_rl == 0):
        raise ValueError("Нужен положительный вес CE или REINFORCE")
    if lambda_rl and (candidates < 2 or len(evaluators) != len(cases)):
        raise ValueError("REINFORCE нужен оценщик на задачу и минимум два кандидата")
    synchronize(device)
    started = perf_counter()
    tables = torch.from_numpy(contexts(cases, context_rows, rng)).to(device)
    context = policy.encoder(tables)
    synchronize(device)
    coded = perf_counter()
    ce = context.new_zeros(())
    if lambda_ce:
        ce = policy.supervised_loss(context, [c["reference"] for c in cases], **source_masks(cases))
        synchronize(device)
    ce_seconds = perf_counter() - coded if lambda_ce else 0.
    rl = context.new_zeros(())
    metrics = dict(J=None, J_median=None, valid=0, count=0, policy_loss=None,
                   decode_s=0., evaluate_s=0., kl_s=0.)
    if lambda_rl:
        rl, metrics = reinforce_batch(policy, context, cases, evaluators, candidates,
                                      entropy_weight, device, reward_mode)
    loss = lambda_ce * ce + lambda_rl * rl
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    synchronize(device)
    return dict(**metrics, ce=float(ce.detach()) if lambda_ce else None, loss=float(loss.detach()),
                grad_norm=float(grad_norm), encode_s=coded-started, ce_s=ce_seconds,
                total_s=perf_counter()-started)


def draw_matrix(ax, graph, outputs, title, *, measured=None, live_only=False, parameter_names=()):
    matrix, labels = graph.matrix(outputs, live_only=live_only, parameter_names=parameter_names)
    ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", interpolation="none")
    ticks = range(len(labels))
    font_size = 7 if len(labels) > 30 else 8
    ax.set_xticks(ticks, labels, rotation=65, ha="right", fontsize=font_size)
    ax.set_yticks(ticks, labels, fontsize=font_size)
    if measured is not None:
        unmeasured = (set(INPUTS) - set(measured)) | set(PARAMETERS[len(parameter_names):])
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            if tick.get_text() in unmeasured:
                tick.set_color("#a04328")
    ax.axhline(len(labels) - len(outputs) - 0.5, color="tab:orange", linewidth=1.5)
    ax.set(xlabel="Источник (столбец)", ylabel="Получатель (строка)", title=title)
    return matrix, labels


@torch.no_grad()
def forecast_graphs(policy, cases, context_rows, device):
    was_training = policy.training
    policy.eval()
    try:
        tables = torch.from_numpy(contexts(cases, context_rows)).to(device)
        context = policy.encoder(tables)
        graphs, _, _ = policy.decode(context, [len(c["outputs"]) for c in cases],
                                     greedy=True, **source_masks(cases))
        return graphs
    finally:
        policy.train(was_training)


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


def show_training_evolution(cases, directory, plt):
    records = sorted(
        (json.loads(path.read_text()) for path in directory.glob("step_*.json")),
        key=lambda record: record["step"],
    )
    if not records:
        return
    for case in cases:
        panels = [("Эталон", case["reference"])]
        for record in records:
            item = next((item for item in record["cases"] if item["case"] == case["name"]), None)
            if item is None:
                continue
            data = item["graph"]
            graph = Graph(tuple(map(tuple, data["nodes"])), tuple(data["roots"]))
            title = "До обучения" if record["step"] == 0 else f"Шаг {record['step']}"
            panels.append((f"{title} · D={item['structure_distance']:.2f}", graph))
        columns = min(3, len(panels))
        rows = (len(panels) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 5.1 * rows),
                                 squeeze=False, layout="constrained")
        for ax, (title, graph) in zip(axes.flat, panels):
            draw_matrix(ax, graph, case["outputs"], title, measured=case["inputs"],
                        parameter_names=case["parameter_names"])
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(case["name"])
        fig.savefig(directory / f"{case['name']}_evolution.png", dpi=140)
        plt.show()
        plt.close(fig)


def show_results(policy, cases, evaluators, context_rows, device, out, plt, *, show_plots=True):
    graphs = forecast_graphs(policy, cases, context_rows, device)
    reports = []
    for case, graph, evaluator in zip(cases, graphs, evaluators):
        print("\n" + case["name"])
        outputs = case["outputs"]
        names = case["parameter_names"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
        reference, ref_labels = draw_matrix(
            axes[0], case["reference"], outputs, "Эталонная смежность", measured=case["inputs"],
            parameter_names=names,
        )
        prediction, pred_labels = draw_matrix(
            axes[1], graph, outputs, "Смежность прогноза", measured=case["inputs"],
            parameter_names=names,
        )
        fig.savefig(out / f"{case['name']}_adjacency.png", dpi=140)
        if show_plots:
            plt.show()
        plt.close(fig)
        np.savez(out / f"{case['name']}_adjacency.npz", reference=reference, prediction=prediction,
                 reference_labels=ref_labels, prediction_labels=pred_labels)
        distance = graph_distance(graph, case["reference"])
        report = dict(case=case["name"], graph=asdict(graph), structure_distance=distance, stages=[])
        # Record partial graphs at the same granularity as the autoregressive actions.
        for i in range(len(graph.nodes) + 1):
            roots = graph.roots if i == len(graph.nodes) else ()
            partial = Graph(graph.nodes[:i], roots)
            z, labels = partial.matrix(outputs if roots else (), live_only=False, parameter_names=names)
            report["stages"].append(dict(step=i, labels=labels, adjacency=z.tolist()))
        x, y = case["splits"]["train"]
        xt, yt = case["splits"]["test"]
        try:
            fit = fit_graph(graph, x, y, require_identifiable=True)
            fitted = dict(zip(fit.ids, fit.weights.tolist()))
            yhat = predict(graph, xt, fit)
            formulas = graph.formulas(outputs, fitted, parameter_names=names)
            report.update(weights={names[i]: value for i, value in fitted.items()},
                          formulas=formulas, test_mse=float(np.mean((yhat-yt) ** 2)))
            for equation in formulas:
                print(equation)
            print("MSE на test", report["test_mse"], "| расхождение структуры", round(distance, 3))
            fig, axes = plt.subplots(1, len(outputs), figsize=(9, 3.8), squeeze=False, layout="constrained")
            for i, (name, ax) in enumerate(zip(outputs, axes[0])):
                ax.scatter(yt[:, i], yhat[:, i], s=8, alpha=.4)
                low = float(min(yt[:, i].min(), yhat[:, i].min()))
                high = float(max(yt[:, i].max(), yhat[:, i].max()))
                ax.plot([low, high], [low, high], color="tab:orange")
                ax.set(xlabel="Наблюдение", ylabel="Прогноз", title=name)
            fig.savefig(out / f"{case['name']}_test.png", dpi=140)
            if show_plots:
                plt.show()
            plt.close(fig)
            try:
                report["deletion_audit"] = audit_removals(evaluator, graph)
                for row in report["deletion_audit"]:
                    print("Аудит", row)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
                report["audit_reason"] = str(e)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            report["test_reason"] = str(e)
            print("Оценка прогноза недоступна.", e)
        reports.append(report)
    (out / "predictions.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    return reports
