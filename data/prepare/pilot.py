"""Load the first three Lab 4 cases from existing notebooks and saved runs."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from lab3_core.dataset import make_arrays
from lab3_core.graph import NAMES
from lab3_core.heads_graph import HeadsSpec
from lab3_core.lab2_reference.data import load_cylinder as load_cylinder_fields
from lab3_core.lab2_reference.model import derivative
from lab3_core.symbolic_graph import OPS, ExpressionGraph, GraphSpec, reference_graph


ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")
STARTER_SPEC = HeadsSpec(coefficient_count=2, max_ops=30)
CYLINDER_RUN = ROOT / "lab3/results/kaggle_20261113_205409"
TOY_RUN = ROOT / "euler-quadrants-lab/cnn_gru_rl_20261110_155151_results"
CYLINDER_DATA = ROOT / "lab3/data/processed"


@dataclass(frozen=True)
class CaseData:
    name: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    splits: dict[str, tuple[np.ndarray, np.ndarray]]
    reference: ExpressionGraph
    spec: HeadsSpec
    known_weights: tuple[float, ...] | None
    zero_columns: tuple[int, ...]
    train_time_index: np.ndarray | None = None
    frame_indices: dict[str, np.ndarray] | None = None

    def graph_inputs(self, x):
        """Map the compact table into the existing Lab 3 executor's input slots."""
        if x.shape[1] != len(self.input_names):
            raise ValueError(f"{self.name}: incorrect input width")
        return np.pad(x, ((0, 0), (0, len(NAMES) - x.shape[1])))


def _read_tables(path, x_suffix, input_count):
    with np.load(path, allow_pickle=False) as archive:
        tables = {
            split: (archive[f"{split}_{x_suffix}"], archive[f"{split}_y"])
            for split in SPLITS
        }
    for split, (x, y) in tables.items():
        if x.ndim != 2 or x.shape[1] != input_count or y.shape != (len(x), 2):
            raise ValueError(f"{path.name}: unexpected table shape in {split}")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{path.name}: nonfinite observations in {split}")
    return tables


def load_cylinder():
    """Keep the original time split and the analytical Navier–Stokes structure."""
    tables = _read_tables(CYLINDER_RUN / "samples_dataset.npz", "x", len(NAMES))
    manifest = json.loads((CYLINDER_RUN / "dataset_manifest.json").read_text())
    times = np.asarray(manifest["train_time_index"], dtype=int)
    return _cylinder_case(tables, times)


def _cylinder_case(tables, times, frame_indices=None):
    # The reference helper names the two slots nu and beta. The evaluator uses
    # w0 and w1 in those same slots, so the graph indices need no translation.
    reference_spec = GraphSpec(parameter_names=("nu", "beta"), max_ops=STARTER_SPEC.max_ops)
    reference = reference_graph(reference_spec).validate(STARTER_SPEC)
    if times.shape != (len(tables["train"][0]),):
        raise ValueError("Cylinder wake: time index does not match training observations")
    return CaseData(
        name="cylinder_wake",
        input_names=NAMES,
        output_names=("u_t", "v_t"),
        splits=tables,
        reference=reference,
        spec=STARTER_SPEC,
        known_weights=None,
        zero_columns=(NAMES.index("p_x"), NAMES.index("p_y")),
        train_time_index=times,
        frame_indices=frame_indices,
    )


def load_cylinder_pilot(points_per_frame=8, seed=17):
    """Reuse spatial probes across frames. Hold out the final fifth of raw frames."""
    fields, _ = load_cylinder_fields(CYLINDER_DATA)
    frame_count = len(fields["time"])
    test_start = 4 * frame_count // 5
    validation_start = 4 * test_start // 5
    boundaries = (0, validation_start, test_start, frame_count)
    rng = np.random.default_rng(seed)
    tables, indices = {}, {}
    probes = None
    for split, start, stop in zip(SPLITS, boundaries[:-1], boundaries[1:]):
        part = {**fields, **{key: fields[key][start:stop] for key in ("u", "v", "p", "time")}}
        # Differentiate inside each interval so the stencil cannot cross the split.
        x, y = make_arrays(part, derivative)
        frames = np.arange(start + 3, stop - 2)  # make_arrays drops one frame, then trims both ends.
        if len(frames) != len(x) or not len(frames):
            raise ValueError(f"Cylinder wake: invalid usable frame range for {split}")
        spatial_size = x.shape[1] * x.shape[2]
        if probes is None:
            if not 1 <= points_per_frame <= spatial_size:
                raise ValueError("points_per_frame must fit the interior spatial grid")
            probes = np.sort(rng.choice(spatial_size, points_per_frame, replace=False))
        sampled_x = x.reshape(len(frames), spatial_size, len(NAMES))[:, probes]
        sampled_y = y.reshape(len(frames), spatial_size, 2)[:, probes]
        tables[split] = (sampled_x.reshape(-1, len(NAMES)), sampled_y.reshape(-1, 2))
        indices[split] = np.repeat(frames, points_per_frame)
    return _cylinder_case(tables, indices["train"], frame_indices=indices)


def load_polynomial(name):
    """Build the reference from the synthetic data generator's two formulas."""
    spec = STARTER_SPEC
    nodes = []

    def op(kind, a, b=-1):
        node = spec.start + len(nodes)
        nodes.append((OPS.index(kind), a, b))
        return node

    x, y = 0, 1
    total = op("add", x, y)
    if name == "control":
        f, g = total, op("square", total)
        weights = (1.7, -0.8)
    elif name == "mixed_polynomial":
        f = op("mul", total, op("sub", x, y))
        g = op("mul", op("mul", x, y), total)
        weights = (1.2, -0.7)
    else:
        raise ValueError(f"Unknown polynomial case: {name}")
    w0, w1 = (spec.sources.index(weight) for weight in spec.parameter_names)
    roots = (op("mul", w0, f), op("mul", w1, g))
    graph = ExpressionGraph(tuple(nodes), roots).validate(spec)
    path = TOY_RUN / name / "data.npz"
    tables = _read_tables(path, "xy", 2)
    case = CaseData(name, ("x", "y"), ("f", "g"), tables, graph, spec, weights, (1,))

    # Verify the translated graph against the saved noiseless targets in every split.
    with np.load(path, allow_pickle=False) as archive:
        for split, (features, _) in tables.items():
            predicted = graph.evaluate(case.graph_inputs(features), weights, spec)
            np.testing.assert_allclose(predicted, archive[f"{split}_clean"], atol=1e-12)
    return case


def load_starter_cases():
    return [load_cylinder(), load_polynomial("control"), load_polynomial("mixed_polynomial")]


def load_pilot_cases():
    return [load_cylinder_pilot(), load_polynomial("control"), load_polynomial("mixed_polynomial")]


if __name__ == "__main__":
    for case in load_pilot_cases():
        sizes = {split: (x.shape, y.shape) for split, (x, y) in case.splits.items()}
        zeroed = tuple(case.input_names[i] for i in case.zero_columns)
        print(f"{case.name}: {sizes}; zeroed inputs {zeroed}")
        if case.frame_indices:
            print("  frame ranges:", {key: (ids.min().item(), ids.max().item())
                                      for key, ids in case.frame_indices.items()})
