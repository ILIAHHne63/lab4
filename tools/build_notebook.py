"""Export the same experiment and prepared observations as one Kaggle notebook."""

import base64
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat

from data.synthetic import HOLDOUT_FORMULAS, TRAIN_FORMULAS
from lab4_core.network.graph import Graph
from tools import presentation


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES = (
    "data/__init__.py",
    "data/loader.py",
    "data/synthetic.py",
    "main.py",
    "train.py",
    "lab4_core/__init__.py",
    "lab4_core/config.py",
    "lab4_core/network/expressions.py",
    "lab4_core/network/graph.py",
    "lab4_core/network/graph_unet.py",
    "lab4_core/network/legacy_table_encoder.py",
    "lab4_core/network/unet_gru.py",
    "lab4_core/losses/cross_entropy.py",
    "lab4_core/losses/rl/graph_loss.py",
    "lab4_core/losses/rl/kl.py",
    "lab4_core/losses/rl/reinforce.py",
    "lab4_core/reports/audit.py",
    "lab4_core/reports/figures.py",
    "lab4_core/reports/results.py",
    "lab4_core/reports/slideshow.py",
)


CONFIG = """
config = Config(
    group="all",                    # all, lab1, controls, measured, synthetic, published
    modes=("ce", "hybrid", "rl"),   # Только RL: modes="rl" или modes=("rl",)
    updates=150,                    # Обновлений на каждый режим
    candidates=4,                   # Кандидатов на одну задачу в REINFORCE
    context_rows=24,                # Строк в окне таблицы
    max_ops=22,
    hidden=128,                     # Ширина MLP и размер состояния GRU
    data_encoder="row_mlp",         # Общая MLP для строк исходной таблицы
    table_layers=3,                 # Число обучаемых слоёв MLP для каждой строки
    unet_width=16,                  # Используется только старым энкодером unet1d
    graph_unet_width=4,              # 0 отключает 2D U-Net текущего графа
    synthetic_experiment=True,      # 14 train и 6 отдельных задач для проверки структуры
    holdout_candidates=0,           # По умолчанию оцениваем самостоятельный жадный граф
    learning_rate=3e-4,
    seed=17,
    lambda_nmse=1.0,
    lambda_edges=0.002,
    lambda_kl=1e-6,
    lambda_graph=0.5,               # 0 убирает эталон из награды
    kl_rows=256,                    # Размер первого окна train до выравнивания по кадрам
    entropy_weight=0.05,
    invalid_penalty=20.0,
    reward_mode="rank",             # raw: награда равна -J
    snapshot_every=25,
    frame_interval_ms=2000,
)
"""

REFERENCE_BOARD = """
from html import escape
from IPython.display import FileLink, HTML, display

working = Path("/kaggle/working")
board_path = (working if working.is_dir() else Path(runtime.name)) / "lab4_reference.html"
reference_board = write_reference_board([*ALL_CASES, *SYNTHETIC_TRAIN, *SYNTHETIC_VAL], board_path)
display(FileLink(reference_board, result_html_prefix="Открыть доску отдельно: "))
content = escape(reference_board.read_text(encoding="utf-8"), quote=True)
display(HTML(f'<iframe title="Просмотр эталонных графов" sandbox="allow-scripts" '
             f'style="width:100%;height:730px;border:0" srcdoc="{content}"></iframe>'))
"""

TRAINING = """
from dataclasses import replace
import json

OUT, histories = None, None
root = Path("/kaggle/working")
if not torch.cuda.is_available():
    raise RuntimeError("Включите GPU в настройках Kaggle")
run_config = replace(config, regimes=config.regimes.copy())
run_cases, heldout = prepare_cases(ALL_CASES, run_config, (SYNTHETIC_TRAIN, SYNTHETIC_VAL))
OUT, histories = train(run_cases, run_config, torch.device("cuda"), root, validation_cases=heldout)
"""

LOSSES = """
if OUT is None:
    raise RuntimeError("Сначала успешно выполните ячейку обучения")
plot_learning(OUT, histories, run_config.regimes)
plt.show()
"""

DASHBOARD = """
from html import escape
from IPython.display import FileLink, HTML, display

if OUT is None:
    raise RuntimeError("Сначала успешно выполните ячейку обучения")
dashboard = write_slideshow([*run_cases, *heldout], OUT, run_config.modes,
                            interval_ms=run_config.frame_interval_ms)
display(FileLink(dashboard))
content = escape(dashboard.read_text(encoding="utf-8"), quote=True)
display(HTML(f'<iframe title="Сравнение режимов" sandbox="allow-scripts" '
             f'style="width:100%;height:900px;border:0" srcdoc="{content}"></iframe>'))
"""

ARCHIVE = """
from shutil import make_archive

if OUT is None:
    raise RuntimeError("Сначала успешно выполните ячейку обучения")
archive = Path(make_archive(str(OUT), "zip", OUT))
display(FileLink(archive))
"""


def packed_runtime():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name in RUNTIME_FILES:
            archive.write(ROOT / name, name)
        for name in ("data/prepared/observations.npz", "data/prepared/cases.json"):
            archive.write(ROOT / name, name)
    return base64.b64encode(buffer.getvalue()).decode()


def setup_code():
    return f"""
# Встроенный архив содержит тот же код и таблицы, что и репозиторий.
import base64
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
import torch

runtime = TemporaryDirectory(prefix="lab4-")
bundle = Path(runtime.name) / "bundle.zip"
bundle.write_bytes(base64.b64decode({packed_runtime()!r}))
with ZipFile(bundle) as archive:
    archive.extractall(runtime.name)
sys.path.insert(0, runtime.name)

from data.loader import contexts, load_cases
from data.synthetic import synthetic_collection
from lab4_core.network.graph import COLUMNS, INPUTS
from lab4_core.network.unet_gru import UNetGRU
from lab4_core.reports.figures import draw_dag, draw_matrix, plot_learning
from lab4_core.reports.slideshow import write_reference_board, write_slideshow
from lab4_core.losses.rl.graph_loss import Evaluator
from lab4_core.config import Config
from main import prepare_cases
from train import train

ALL_CASES = load_cases(Path(runtime.name) / "data/prepared")
SYNTHETIC_TRAIN, SYNTHETIC_VAL = synthetic_collection()
"""


def topics_with_graph_formulas():
    cases = json.loads((ROOT / "data/prepared/cases.json").read_text())
    text = presentation.TOPICS
    for case in cases:
        nodes = tuple(map(tuple, case["graph"]["nodes"]))
        graph = Graph(nodes, tuple(case["graph"]["roots"]))
        formulas = graph.formulas(case["outputs"], parameter_names=case["parameter_names"])
        rendered = "<br>".join(f"`{formula}`" for formula in formulas)
        text = text.replace("{{" + case["name"] + "}}", rendered)
    return text


def synthetic_table():
    rows = ["### Дополнительные синтетические задачи",
            "",
            "Одна таблица на формулу. `x` и `y` — входные столбцы, `f` — цель.",
            "Слоты `a` и `b` используются для коэффициентов, которые подбираются МНК.",
            "",
            "При интервенции зануляем указанный входной столбец. Прочерк означает, "
            "что интервенцию пропускаем. В этих формулах единственный используемый вход "
            "нужен для оценки коэффициентов.",
            "",
            "| Назначение | Задача | Эталон | Зануляем при интервенции |",
            "| --- | --- | --- | --- |"]
    for role, cases in (("Train", TRAIN_FORMULAS), ("Holdout", HOLDOUT_FORMULAS)):
        for _, title, formula, _, zero_input in cases:
            intervention = "—" if zero_input is None else rf"${zero_input}\leftarrow 0$"
            rows.append(f"| {role} | {title} | `f = {formula}` | {intervention} |")
    return "\n".join(rows)


def build():
    markdown = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    diagram = base64.b64encode((ROOT / "docs/unet-gru.png").read_bytes()).decode()
    diagram_cell = code(
        "import base64\nfrom IPython.display import Image, display\n"
        f"display(Image(data=base64.b64decode({diagram!r})))",
        metadata={"jupyter": {"source_hidden": True}, "tags": ["hide-input"]},
        outputs=[nbformat.v4.new_output("display_data", data={"image/png": diagram})],
    )
    cells = [
        markdown(presentation.INTRO.strip()),
        diagram_cell,
        markdown(topics_with_graph_formulas().strip()),
        markdown(presentation.EQUATIONS.strip()),
        markdown(synthetic_table()),
        code(setup_code().strip(), metadata={"jupyter": {"source_hidden": True}, "tags": ["hide-input"]}),
        markdown(presentation.GRAPH.strip()),
        code(presentation.GRAPH_CODE.strip()),
        code(REFERENCE_BOARD.strip()),
        markdown(presentation.INPUT.strip()),
        code(presentation.INPUT_CODE.strip()),
        markdown(presentation.NETWORK.strip()),
        markdown(presentation.CONFIG.strip()),
        code(CONFIG.strip()),
        code(presentation.CONFIG_AFTER.strip()),
        markdown(presentation.TRAINING.strip()),
        code(presentation.BASELINE_CODE.strip()),
        code(TRAINING.strip()),
        markdown(presentation.LOSSES.strip()),
        code(LOSSES.strip()),
        markdown(presentation.RESULTS.strip()),
        code(DASHBOARD.strip()),
        code(presentation.SUMMARY_CODE.strip()),
        markdown(presentation.SYNTHETIC_VALIDATION.strip()),
        code(presentation.SYNTHETIC_VALIDATION_CODE.strip()),
        code(ARCHIVE.strip()),
        markdown(presentation.ASSIGNMENT.strip()),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": False},
    })
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<lab4 cell>", "exec")
    nbformat.validate(notebook)
    path = ROOT / "lab4_collection_kaggle.ipynb"
    nbformat.write(notebook, path)
    return path


if __name__ == "__main__":
    print(build())
