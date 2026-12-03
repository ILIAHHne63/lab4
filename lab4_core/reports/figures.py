"""Graph, adjacency and learning curves."""

import matplotlib.pyplot as plt
import numpy as np

from lab4_core.network.graph import INPUTS, PARAMETERS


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


def draw_dag(ax, graph, outputs, parameter_names=()):
    """Draw exactly the active vertices represented in the compact adjacency matrix."""
    matrix, labels = graph.matrix(outputs, parameter_names=parameter_names)
    levels = np.zeros(len(labels), dtype=int)
    edges = list(zip(*matrix.nonzero()))
    for receiver, source in edges:
        levels[receiver] = max(levels[receiver], levels[source] + 1)
    levels[-len(outputs):] = levels.max()
    coordinates = {}
    for level in sorted(set(levels)):
        vertices = np.flatnonzero(levels == level)
        for row, vertex in enumerate(vertices):
            coordinates[vertex] = (2 * level, (len(vertices) - 1) / 2 - row)

    for receiver, source in edges:
        ax.annotate("", xy=coordinates[receiver], xytext=coordinates[source],
                    arrowprops=dict(arrowstyle="->", color="#64748b", shrinkA=21, shrinkB=24))
    for vertex, label in enumerate(labels):
        if label in outputs:
            color = "#e9d5ff"
        elif label in parameter_names:
            color = "#fef3c7"
        elif label in INPUTS:
            color = "#dbeafe"
        else:
            color = "#dcfce7"
        ax.text(*coordinates[vertex], label, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="#64748b"))
    ax.set_xlim(-0.9, 2 * levels.max() + 0.9)
    ys = [y for _, y in coordinates.values()]
    ax.set_ylim(min(ys) - 0.75, max(ys) + 0.75)
    ax.set_title("Эталонный вычислительный граф")
    ax.axis("off")


def plot_learning(directory, histories, regimes):
    """CE on reference actions and J/validity on the current sampled batch."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout="constrained")
    for mode, history in histories.items():
        steps = [row["step"] for row in history]
        ce_weight, rl_weight = regimes[mode]
        if ce_weight:
            axes[0].plot(steps, [row["ce"] for row in history], label=mode)
        if rl_weight:
            axes[1].plot(steps, [row["J_median"] for row in history], label=mode)
            axes[2].plot(steps, [row["valid"] / row["count"] for row in history], label=mode)
    for ax, title in zip(axes, ("CE на эталоне", "Медиана J валидных кандидатов",
                                "Доля валидных кандидатов")):
        ax.set(title=title, xlabel="Обновление")
        if ax.lines:
            ax.legend()
    fig.savefig(directory / "training.png", dpi=140)
    return fig
