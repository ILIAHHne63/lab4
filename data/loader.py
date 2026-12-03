"""Read the prepared observations and put values, availability, and roles into separate channels."""

import json

import numpy as np

from lab4_core.network.graph import COLUMNS, Graph, INPUTS, OUTPUTS, PARAMETERS


def load_cases(directory):
    metadata = json.loads((directory / "cases.json").read_text())
    cases = []
    with np.load(directory / "observations.npz", allow_pickle=False) as archive:
        for record in metadata:
            case = record.copy()
            name = case["name"]
            graph = case.pop("graph")
            case["reference"] = Graph(tuple(map(tuple, graph["nodes"])), tuple(graph["roots"]))
            case["splits"] = {
                split: (archive[f"{name}_{split}_x"], archive[f"{name}_{split}_y"])
                for split in ("train", "validation", "test")
            }
            case["frames"] = archive.get(f"{name}_frames")
            if case.get("normalize_context"):
                x, y = case["splits"]["train"]
                columns = [INPUTS.index(key) for key in case["inputs"]]
                normalized_x = x.copy()
                normalized_x[:, columns] = standardize(x[:, columns].astype(np.float64))
                case["context_train"] = (normalized_x, standardize(y))
            cases.append(case)
    return cases


def standardize(values):
    centered = values - values.mean(axis=0)
    scale = values.std(axis=0)
    return centered / np.where(scale > 0, scale, 1)


def contexts(cases, count, rng=None):
    batch = []
    for case in cases:
        x, y = case.get("context_train", case["splits"]["train"])
        if not 1 <= count <= len(x):
            raise ValueError("context_rows должен быть положительным и помещаться в train каждой задачи")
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


def table_tensor(x, y, rows, output_indices):
    """Create [3D, N]: value, measured indicator, target indicator."""
    values = np.full((len(rows), len(COLUMNS)), np.nan)
    values[:, :len(INPUTS)] = x[rows]
    values[:, len(INPUTS) + np.asarray(output_indices, dtype=int)] = y[rows]
    present = np.isfinite(values)
    target = np.zeros_like(present)
    target[:, len(INPUTS) + np.asarray(output_indices, dtype=int)] = True
    return np.concatenate((np.where(present, values, 0.), present, target), axis=1).T.astype(np.float32)


CASE_GROUPS = ("all", "lab1", "controls", "measured", "synthetic", "published")


def select_cases(cases, group):
    if group == "all":
        return cases
    if group in {"lab1", "controls"}:
        return [case for case in cases if case.get("group") == group]
    kinds = {
        "measured": {"measurement"},
        "published": {"measurement", "simulation", "analytic"},
        "synthetic": {"synthetic"},
    }
    return [case for case in cases if case["kind"] in kinds[group]]


def source_masks(cases, repeats=1):
    """Derive both masks from experiment metadata, independent of target edges."""
    inputs = [[name in case["inputs"] for name in INPUTS] for case in cases]
    parameters = [[i < len(case["parameter_names"]) for i in range(len(PARAMETERS))]
                  for case in cases]
    return dict(input_mask=np.repeat(inputs, repeats, axis=0),
                parameter_mask=np.repeat(parameters, repeats, axis=0))
