"""Different structures with the same observation columns and parameter mask."""

import numpy as np

from data.loader import standardize
from lab4_core.network.expressions import reference_graph
from lab4_core.network.graph import INPUTS


# One table per formula. Every case exposes the same input and coefficient slots.
# The final field selects the input to zero, or None to skip the intervention.
TRAIN_FORMULAS = (
    ("linear_x", "Линейная зависимость от x", "a*x", (-2.2, 0), None),
    ("linear_y", "Линейная зависимость от y", "a*y", (1.7, 0), None),
    ("sum", "Линейная комбинация x и y", "a*x + b*y", (-4.0, 0.8), "y"),
    ("mixed", "x и его квадрат", "a*x + b*x**2", (-0.4, 2.4), None),
    ("square_y", "Квадрат y", "a*y**2", (-3.1, 0), None),
    ("square_sum", "Квадрат суммы", "a*(x + y)**2", (2.3, 0), "y"),
    ("product_linear", "Произведение и линейный член", "a*(x*y) + b*x", (2.0, -0.65), "y"),
    ("log_linear", "Логарифм и линейный член", "a*log(1 + x) + b*y", (1.1, -0.8), "y"),
    ("log_y", "Логарифм от 1 + y", "a*log(1 + y)", (-1.6, 0), None),
    ("rational_square", "Квадратичный знаменатель", "a*(x/(1 + y**2))", (-2.0, 0), "y"),
    ("rational_xy", "Отношение двух сдвинутых входов", "a*((1 + x)/(1 + y))", (0.8, 0), "y"),
    ("reciprocal_linear", "Обратная зависимость и линейный член",
     "a*(1/(1 + x)) + b*y", (-0.7, 0.6), "y"),
    ("product_log", "Произведение и логарифм", "a*(x*y) + b*log(1 + x)", (-1.3, 0.9), "y"),
    ("shifted_product", "Произведение сдвинутых входов", "a*((1 + x)*(1 + y))", (1.4, 0), "y"),
)

HOLDOUT_FORMULAS = (
    ("square", "Квадрат x", "a*x**2", (-3.2, 0), None),
    ("square_y", "Квадрат x и линейный член y", "a*x**2 + b*y", (-1.6, -0.35), "y"),
    ("square_difference_log", "Квадрат разности и логарифм",
     "a*(x - y)**2 + b*log(1 + y)", (1.3, -0.75), "y"),
    ("rational_sum", "Сумма с квадратичным знаменателем",
     "a*((x + y)/(1 + x**2))", (-1.9, 0), "y"),
    ("product", "Произведение x и y", "x*y", (0, 0), "y"),
    ("square_difference", "Квадрат разности", "a*(x - y)**2", (1.7, 0), "y"),
)


def synthetic_collection():
    """Return extra training cases and an independent structural validation set."""
    rng = np.random.default_rng(42)
    training = [
        _case(f"synthetic_train_{name}", f"Синтетика · train · {title}",
              formula, weights, rng, "synthetic_train", zero_input)
        for name, title, formula, weights, zero_input in TRAIN_FORMULAS
    ]
    heldout_rng = np.random.default_rng(2042)
    validation = [
        _case(f"synthetic_holdout_{name}", f"Синтетика · holdout · {title}",
              formula, weights, heldout_rng, "synthetic_validation", zero_input)
        for name, title, formula, weights, zero_input in HOLDOUT_FORMULAS
    ]
    return training, validation


def _case(name, title, formula, coefficients, rng, group, zero_input):
    inputs = ("x", "y")
    parameters = ("a", "b")
    columns = [INPUTS.index(key) for key in inputs]
    reference = reference_graph(inputs, parameters, (formula,))
    splits = {}
    for split, rows in (("train", 192), ("validation", 128), ("test", 128)):
        x = np.full((rows, len(INPUTS)), np.nan)
        x[:, columns] = rng.uniform(-0.9, 0.9, size=(rows, len(columns)))
        offset, design, ids = reference.design(x)
        exact = offset + design @ np.take(coefficients, ids)
        noise = rng.normal(0.0, 0.001 * np.std(exact), exact.shape)
        splits[split] = x, exact + noise

    x, y = splits["train"]
    x_context = x.copy()
    x_context[:, columns] = standardize(x[:, columns])
    return dict(name=name, title=title, kind="synthetic", group=group, reference=reference,
                inputs=inputs, outputs=("f",), parameter_names=parameters,
                zero_columns=[] if zero_input is None else [INPUTS.index(zero_input)],
                splits=splits, frames=None,
                context_train=(x_context, standardize(y)),
                description=f"f = {formula}")
