"""Generate the U-Net–GRU diagram included in the defense notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_architecture(path, *, mlp_detail="Общая MLP на каждой строке\nАгрегация обучаемых представлений"):
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("#f6f8fc")
    ax.set(xlim=(0, 13), ylim=(0, 7))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def box(x, y, width, height, title, detail, color):
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=0.12",
                               facecolor=color, edgecolor="#b6c4d6", linewidth=1)
        ax.add_patch(patch)
        ax.text(x + 0.15, y + height - 0.19, title, va="top",
                fontsize=11, weight="bold", color="#182840")
        ax.text(x + 0.15, y + height - 0.45, detail, va="top",
                fontsize=8.9, color="#354961", linespacing=1.35)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color="#526985", lw=1.5, shrinkA=2, shrinkB=2))

    ax.text(0.35, 6.62, "U-Net–GRU с обратной связью по графу",
            fontsize=19, weight="bold", color="#182840")
    ax.text(0.35, 6.23, "Таблица и частичный граф идут по отдельным веткам.",
            fontsize=10.4, color="#354961")

    box(0.35, 4.77, 3.1, 1.10, "Наблюдения X и Y",
        "Значения, наличие, роль\nТензор [B, 3D, N]", "#dceefd")
    box(3.83, 4.77, 3.5, 1.10, "MLP · данные",
        mlp_detail, "#e4e9fb")

    box(0.35, 3.20, 3.1, 1.10, "Частичный граф Gₜ",
        "Завершённые вершины\nПорядок рёбер и типы узлов", "#ddf3ec")
    box(3.83, 3.20, 3.5, 1.10, "2D U-Net · граф",
        "Обновляется перед новым узлом", "#ddf3ec")

    box(8.15, 4.15, 4.50, 1.30, "GRU · один шаг генерации",
        "Контексты данных и графа\nОперация → аргумент 1 → аргумент 2¹", "#eee5fc")
    box(8.15, 2.35, 4.50, 1.08, "Запись вершины",
        "Добавляем узел после выбора аргументов\nГотовый граф отдаём на оценку после STOP", "#ddf3ec")

    arrow((3.45, 5.32), (3.83, 5.32))
    arrow((3.45, 3.75), (3.83, 3.75))
    arrow((7.33, 5.22), (8.15, 5.07))
    arrow((7.33, 3.85), (8.15, 4.40))
    arrow((10.4, 4.15), (10.4, 3.43))
    ax.plot([8.15, 1.90], [2.78, 2.78], color="#526985", lw=1.5)
    arrow((1.90, 2.78), (1.90, 3.20))
    ax.text(4.0, 2.91, "следующая итерация с новым Gₜ₊₁", fontsize=9, color="#354961")

    box(0.35, 0.70, 5.87, 1.09, "CE · эталонная последовательность",
        "Для CE частичный граф строится по эталонным действиям.", "#e4e9fb")
    box(6.6, 0.70, 6.05, 1.09, "REINFORCE · сэмплированная последовательность",
        "Каждый кандидат получает свой граф, МНК и оценку J.", "#fff0d6")
    arrow((10.4, 2.35), (10.4, 1.79))
    ax.text(0.35, 0.25, "¹ Второй аргумент выбирается, только если операция бинарная.",
            fontsize=9.4, color="#354961")

    fig.savefig(path, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture(Path(__file__).resolve().parents[1] / "docs/unet-gru.png")
