"""ЛР4. Запуск эксперимента от таблиц наблюдений до отчёта."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from shutil import make_archive

import torch

from data.loader import CASE_GROUPS, load_cases, select_cases
from data.synthetic import synthetic_collection
from lab4_core.config import Config
from lab4_core.reports.figures import plot_learning
from lab4_core.reports.slideshow import write_slideshow
from train import train


ROOT = Path(__file__).resolve().parent


def main():
    config, device = read_options()

    # 1. Собираем обучающие задачи и отдельно оставляем новые структуры.
    tables = load_cases(ROOT / "data/prepared")
    training_cases, heldout_cases = prepare_cases(tables, config, synthetic_collection())
    print(f"Обучающих задач: {len(training_cases)} | Отложенных структур: {len(heldout_cases)}")

    # 2. Для каждого режима обучаем свою MLP–GRU с U-Net частичного графа.
    #    CE использует эталонные действия, RL оценивает сэмплированные графы.
    #    Отложенные задачи используются внутри train только для прогноза и оценки.
    directory, histories = train(
        training_cases, config, device, ROOT / "runs", validation_cases=heldout_cases
    )

    # 3. Показываем кривые обучения и прогнозы графов по шагам.
    plot_learning(directory, histories, config.regimes)
    dashboard = write_slideshow(
        [*training_cases, *heldout_cases], directory, config.modes,
        interval_ms=config.frame_interval_ms,
    )

    # 4. Сохраняем графики, метрики, чекпойнты и интерактивную доску.
    archive = make_archive(str(directory), "zip", directory)
    print("Интерактивная доска", dashboard)
    print("Архив результатов", archive)


def prepare_cases(base_cases, config, synthetic_sets):
    """Одно и то же разбиение для запуска из терминала и ноутбука."""
    selected = select_cases(base_cases, config.group)
    if not config.synthetic_experiment:
        return selected, []
    synthetic_train, heldout = synthetic_sets
    return [*selected, *synthetic_train], heldout


def read_options():
    defaults = Config()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=CASE_GROUPS, default=defaults.group)
    parser.add_argument("--updates", type=int, default=defaults.updates)
    parser.add_argument("--modes", nargs="+", choices=tuple(defaults.regimes), default=defaults.modes)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = replace(defaults, group=args.group, modes=args.modes, updates=args.updates)
    return config, torch.device(args.device)


if __name__ == "__main__":
    main()
