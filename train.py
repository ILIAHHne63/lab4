"""ЛР4. Обучение U-Net–GRU и проверка восстановленных графов."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from data.loader import contexts, source_masks
from lab4_core.losses.rl.graph_loss import Evaluator, score_candidates
from lab4_core.losses.rl.reinforce import reinforce_loss
from lab4_core.network.unet_gru import UNetGRU
from lab4_core.reports.results import save_results, save_snapshot


def train_step(model, optimizer, cases, evaluators, config, loss_weights, rng, device):
    model.train()
    ce_weight, rl_weight = loss_weights
    started = synchronized_time(device)

    # Полносвязная сеть кодирует одну таблицу наблюдений на задачу.
    tables = torch.from_numpy(contexts(cases, config.context_rows, rng)).to(device)
    context = model.encoder(tables)
    encoded = synchronized_time(device)

    output_counts = [len(case["outputs"]) for case in cases]
    masks = source_masks(cases)

    ce = context.new_zeros(())
    if ce_weight:
        # CE строит частичный граф по эталонным действиям и измеряет их вероятности.
        references = [case["reference"] for case in cases]
        guided = model.build_graphs(context, output_counts, references=references, **masks)
        ce = -guided.log_prob.sum() / guided.action_count.sum()
    ce_done = synchronized_time(device)

    rl = context.new_zeros(())
    metrics = dict(J=None, J_median=None, valid=0, count=0, policy_loss=None,
                   decode_s=0., evaluate_s=0., kl_s=0.)
    if rl_weight:
        # Сэмплируем несколько полных графов из одного контекста каждой задачи.
        candidates = config.candidates
        candidate_outputs = [count for count in output_counts for _ in range(candidates)]
        sampled = model.build_graphs(
            context.repeat_interleave(candidates, dim=0),
            candidate_outputs,
            **source_masks(cases, candidates),
        )
        decoded = synchronized_time(device)

        # Для готовых графов считаем J после МНК. Из J получаем награду.
        scores, kl_seconds = score_candidates(sampled.graphs, evaluators, candidates)
        evaluated = perf_counter()
        # REINFORCE усредняет −(награда − baseline) × log p и вычитает бонус энтропии.
        rl, metrics = reinforce_loss(
            sampled.log_prob, sampled.entropy, scores, candidates,
            config.reward_mode, config.entropy_weight,
        )
        metrics.update(decode_s=decoded-ce_done, evaluate_s=evaluated-decoded, kl_s=kl_seconds)

    # Один шаг Adam после оценки всего батча.
    loss = ce_weight * ce + rl_weight * rl
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    finished = synchronized_time(device)

    return dict(**metrics, ce=float(ce.detach()) if ce_weight else None, loss=float(loss.detach()),
                grad_norm=float(grad_norm), encode_s=encoded-started, ce_s=ce_done-encoded if ce_weight else 0.,
                total_s=finished-started)


@torch.no_grad()
def validate(model, cases, evaluators, config, device, directory, step):
    """Строит жадные графы из фиксированного окна train и оценивает их на validation."""
    model.eval()
    tables = torch.from_numpy(contexts(cases, config.context_rows)).to(device)
    context = model.encoder(tables)
    output_counts = [len(case["outputs"]) for case in cases]
    graphs = model.build_graphs(context, output_counts, greedy=True, **source_masks(cases)).graphs
    save_snapshot(directory, step, graphs, cases, evaluators)
    return graphs


def select_validation_candidate(evaluator, graphs):
    """Choose from model proposals using only their validation error and size."""
    best = None
    best_score = float("inf")
    for graph in dict.fromkeys(graphs):
        quality, _ = evaluator.quality(graph)
        if quality is None:
            continue
        _, mse, edges, _ = quality
        score = mse / evaluator.energy + evaluator.weights[1] * edges
        if score < best_score:
            best = (graph, mse)
            best_score = score
    return best


@torch.no_grad()
def search_holdouts(model, cases, evaluators, greedy_graphs, config, device):
    if not cases or not config.holdout_candidates:
        return {}

    model.eval()
    context = model.encoder(torch.from_numpy(contexts(cases, config.context_rows)).to(device))
    proposals = [[graph] for graph in greedy_graphs]
    output_counts = [len(case["outputs"]) for case in cases]
    # Keep batches of samples small while U-Net encodes the partial graphs.
    for start in range(0, config.holdout_candidates, 16):
        count = min(16, config.holdout_candidates - start)
        batch = model.build_graphs(
            context.repeat_interleave(count, dim=0),
            np.repeat(output_counts, count),
            temperature=1.2,
            **source_masks(cases, count),
        ).graphs
        for i, graphs in enumerate(proposals):
            graphs.extend(batch[i * count:(i + 1) * count])

    selected = {}
    for case, evaluator, graphs in zip(cases, evaluators, proposals, strict=True):
        result = select_validation_candidate(evaluator, graphs)
        if result is not None:
            selected[case["name"]] = result
    return selected


def train_mode(cases, validation_cases, config, mode, device, directory):
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = UNetGRU(
        config.max_ops, config.unet_width, config.hidden,
        graph_unet_width=config.graph_unet_width,
        data_encoder=config.data_encoder,
        context_rows=config.context_rows,
        table_layers=config.table_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    evaluators = [Evaluator(case, config.weights, config.kl_rows, config.invalid_penalty) for case in cases]
    report_cases = [*cases, *validation_cases]
    report_evaluators = evaluators + [
        Evaluator(case, config.weights, config.kl_rows, config.invalid_penalty) for case in validation_cases
    ]
    loss_weights = config.regimes[mode]
    print(mode, "| CE", loss_weights[0], "| REINFORCE", loss_weights[1], flush=True)

    evolution = directory / "evolution"
    evolution.mkdir(parents=True)
    validate(model, report_cases, report_evaluators, config, device, evolution, step=0)

    history = []
    for step in range(1, config.updates + 1):
        info = train_step(model, optimizer, cases, evaluators, config, loss_weights, rng, device)
        history.append(dict(step=step, **info))

        if step % config.snapshot_every == 0 or step == config.updates:
            graphs = validate(model, report_cases, report_evaluators, config, device, evolution, step)
            (directory / "history.json").write_text(json.dumps(history, indent=2))
        if step == 1 or step % 25 == 0 or step == config.updates:
            print_progress(mode, step, info, len(cases))

    # Test и аудит ветвей выполняются для итогового прогноза каждого режима.
    torch.save(model.state_dict(), directory / "policy.pt")
    alternatives = search_holdouts(
        model, validation_cases, report_evaluators[len(cases):], graphs[len(cases):], config, device
    )
    save_results(directory, report_cases, graphs, report_evaluators, alternatives=alternatives)
    typical = median(row["total_s"] for row in (history[2:] or history))
    print(f"{mode} | медиана {typical:.3f} с/шаг", flush=True)
    return history


def train(cases, config, device, destination, *, validation_cases=()):
    if config.updates < 1 or config.snapshot_every < 1:
        raise ValueError("Число обновлений и шаг снимков должны быть положительными")
    if config.holdout_candidates < 0:
        raise ValueError("holdout_candidates должно быть неотрицательным")
    if config.candidates < 2 and any(config.regimes[mode][1] for mode in config.modes):
        raise ValueError("Для REINFORCE нужны минимум два кандидата на задачу")
    if {case["name"] for case in cases} & {case["name"] for case in validation_cases}:
        raise ValueError("Отложенные задачи не должны входить в обучение")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = destination / f"lab4_collection_{timestamp}"
    directory.mkdir(parents=True)
    case_keys = ("name", "inputs", "outputs", "parameter_names", "zero_columns",
                 "kind", "topic", "calibration", "group", "title", "description")
    settings = asdict(config)
    settings["cases"] = [{key: case[key] for key in case_keys if key in case} for case in cases]
    settings["validation_cases"] = [
        {key: case[key] for key in case_keys if key in case} for case in validation_cases
    ]
    (directory / "settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False))

    print(device, "| результаты в", directory)
    torch.set_num_threads(1)
    histories = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for mode in config.modes:
            histories[mode] = train_mode(cases, validation_cases, config, mode, device, directory / mode)
    return directory, histories


def synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def print_progress(mode, step, info, task_count):
    fields = [f"{mode} {step:4d}"]
    if info["ce"] is not None:
        fields.append(f"CE {info['ce']:.4f}")
    if info["count"]:
        median_j = info["J_median"]
        value = "—" if median_j is None else f"{median_j:.5g}"
        fields.append(f"валидных {info['valid']}/{info['count']} | медиана J батча {value}")
        fields.append(f"нулевых среди валидных {info['zero_graphs']}/{info['valid']}")
        fields.append(f"разные награды {info['tasks_with_signal']}/{task_count} задач")
    fields.append(f"{info['total_s']:.2f} с")
    print(" | ".join(fields), flush=True)


if __name__ == "__main__":
    from main import main

    main()
