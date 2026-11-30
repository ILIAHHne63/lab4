"""Build a single Kaggle notebook with locally available pilot data and source code."""

import base64
import io
from pathlib import Path

import nbformat as nb
import numpy as np

from lab4.data import load_pilot_cases
from lab4.graph import INPUTS, NODE_START, WEIGHT_START, Graph


HERE = Path(__file__).resolve().parent
CASE_PARAMETERS = {
    "cylinder_wake": ("ν", "β"),
    "control": ("a_f", "a_g"),
    "mixed_polynomial": ("a_f", "a_g"),
    "damped_spring": ("k1", "damping"),
    "duffing_spring": ("k1", "damping", "k3"),
}


def convert_reference(case):
    from lab3_core.symbolic_graph import OPS

    old = case.reference
    weights = len(case.spec.parameter_names)
    ids = {j: INPUTS.index(name) for j, name in enumerate(case.input_names)}
    ids.update({12 + j: WEIGHT_START + j for j in range(weights)})
    ids[case.spec.start - 2] = len(INPUTS)
    ids[case.spec.start - 1] = len(INPUTS) + 1
    nodes = []
    for i, (op_id, a, b) in enumerate(old.nodes, case.spec.start):
        op = OPS[op_id].upper()
        a, b = ids[a], ids[b] if b >= 0 else -1
        if op == "MUL" and WEIGHT_START <= a < NODE_START:
            op, a, b = "SCALE", b, a
        elif op == "MUL" and WEIGHT_START <= b < NODE_START:
            op = "SCALE"
        ids[i] = NODE_START + len(nodes)
        nodes.append((op, a, b))
    # Insert terminal identities only if the original roots are not already last.
    roots = tuple(ids[root] for root in old.roots)
    end = NODE_START + len(nodes)
    if roots != tuple(range(end - len(roots), end)):
        nodes.extend(("ID", root, -1) for root in roots)
        roots = tuple(range(end, end + len(roots)))
    return Graph(tuple(nodes), roots)


def pack_springs(arrays, metadata):
    from scipy.integrate import solve_ivp

    q, velocity = columns = [INPUTS.index(name) for name in ("q", "q_t")]
    n, w = NODE_START, WEIGHT_START
    linear = (("SCALE", q, w), ("SCALE", velocity, w + 1), ("ADD", n, n + 1))
    cubic = (("SQUARE", q, -1), ("MUL", n + 3, q),
             ("SCALE", n + 4, w + 2), ("ADD", n + 2, n + 5))
    times = np.arange(600) * 0.04
    rng = np.random.default_rng(17)
    for name, k3, nodes in (("damped_spring", 0.0, linear),
                            ("duffing_spring", -0.8, linear + cubic)):
        def dynamics(_, state):
            position, speed = state
            return speed, -1.3 * position - 0.12 * speed + k3 * position**3

        solution = solve_ivp(dynamics, (times[0], times[-1]), (1.4, 0.5),
                             t_eval=times, rtol=1e-9, atol=1e-11)
        if not solution.success:
            raise RuntimeError(solution.message)
        common = np.full((len(times), len(INPUTS)), np.nan)
        common[:, columns] = solution.y.T
        y = dynamics(None, solution.y)[1][:, None]
        graph = Graph(nodes, (n + len(nodes) - 1,))
        offset, features, active = graph.design(common)
        np.testing.assert_allclose(offset + features @ np.take((-1.3, -0.12, k3), active), y)
        observed = y + rng.normal(0.0, 0.001, y.shape)
        for split, start, stop in (("train", 0, 384), ("validation", 384, 480),
                                   ("test", 480, 600)):
            arrays[f"{name}_{split}_x"] = common[start:stop]
            arrays[f"{name}_{split}_y"] = observed[start:stop]
        arrays[f"{name}_frames"] = np.arange(384)
        metadata.append(dict(name=name, inputs=("q", "q_t"), outputs=("q_tt",),
                             parameter_names=CASE_PARAMETERS[name],
                             zero_columns=[velocity], graph=dict(nodes=nodes, roots=graph.roots)))


def pack_cases():
    arrays = {}
    metadata = []
    for case in load_pilot_cases():
        reference = convert_reference(case)
        columns = [INPUTS.index(name) for name in case.input_names]
        for split, (x, y) in case.splits.items():
            common = np.full((len(x), len(INPUTS)), np.nan)
            common[:, columns] = x
            arrays[f"{case.name}_{split}_x"] = common
            arrays[f"{case.name}_{split}_y"] = y
            weights = case.known_weights or (.01, 1.)
            offset, features, active = reference.design(common)
            expected = case.reference.evaluate(case.graph_inputs(x), weights, case.spec)
            np.testing.assert_allclose(offset + features @ np.take(weights, active), expected, atol=1e-12)
        if case.train_time_index is not None:
            arrays[f"{case.name}_frames"] = case.train_time_index
        metadata.append(dict(name=case.name, inputs=case.input_names, outputs=case.output_names,
                             parameter_names=CASE_PARAMETERS[case.name],
                             zero_columns=[columns[i] for i in case.zero_columns],
                             graph=dict(nodes=reference.nodes, roots=reference.roots)))
    pack_springs(arrays, metadata)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue(), metadata


def build():
    blob, metadata = pack_cases()
    modules = {name: (HERE / f"{name}.py").read_text()
               for name in ("graph", "objective", "model", "experiment", "slideshow")}
    encoded = base64.b64encode(blob).decode()
    cells = []
    md = lambda text: cells.append(nb.v4.new_markdown_cell(text.strip()))
    code = lambda text: cells.append(nb.v4.new_code_cell(text.strip()))
    md(r"""
# ЛР4 · прогноз графа с масками · три режима

Пилот на пяти задачах. Две полиномиальные задачи имеют общие входы $x,y$,
две пружины — положение $q$ и скорость $q_t$. Ещё одна задача — течение за цилиндром.
Вход сети содержит наблюдения $(X,Y)$.
После завершения программы строим матрицу смежности, подбираем параметры и проверяем прогноз.
Последние 20% исходных кадров течения отложены для финальной оценки.

В Kaggle включите **Settings → Accelerator → GPU** и выполните **Run All**.
Данные и исходники встроены. В настройках задано 500 обновлений на режим.
Для короткой проверки поставьте UPDATES = 50.
""")
    code("""
UPDATES = 500
RUN_MODES = ["ce", "hybrid", "rl"]  # Можно выбрать один режим для короткой проверки.
REGIMES = {"ce": (1.0, 0.0), "hybrid": (1.0, 0.1), "rl": (0.0, 1.0)}  # CE, RL
SNAPSHOT_EVERY = 25        # Шаг 0, затем снимок каждые 25 обновлений и в конце.
FRAME_INTERVAL_MS = 2000   # Длительность кадра в слайд-шоу.
CANDIDATES_PER_CASE = 8     # Кандидатов на задачу за обновление REINFORCE.
CONTEXT_ROWS = 256         # Строк на вход U-Net на задачу, кратно 4.
MAX_OPS = 22               # Включая SCALE и ID.
HIDDEN = 96
UNET_WIDTH = 16
LEARNING_RATE = 3e-4
SEED = 17

LAMBDA_NMSE = 1.0
LAMBDA_EDGES = 0.002
LAMBDA_KL = 1e-6
LAMBDA_GRAPH = 0.5         # 0 отключает сравнение с эталоном в награде.
KL_ROWS = 256             # Один интервал train, максимум столько строк.
ENTROPY_WEIGHT = 0.05
INVALID_PENALTY = 20.0
REWARD_MODE = "rank"       # "raw": R=-J. "rank": ранжируем внутри одной задачи по J.
""")
    md("""
## 1. Таблицы и эталонные графы

Строка хранит значения, наличие измерений и роль выхода. Всего 21 общий столбец
и 63 канала после преобразования в [B, 63, N]. В исходных данных отсутствие
кодируется NaN и превращается в пару «0, не измерено» при подготовке входа U-Net.
Головы получают жёсткие маски из описания опыта. Недоступные входы и слоты
получают логит минус бесконечность, поэтому их вероятность равна нулю.
Маски одинаковы при CE, семплировании для REINFORCE и финальном прогнозе.
У полиномов в роли Y выступают f и g, у течения — u_t и v_t, у пружин — q_tt.
Для цилиндра разрешены ν и β, для полиномов a_f и a_g.
Пружины используют k1 и damping, у Дуффинга добавляется k3.
Это знаковые коэффициенты правой части, например k1 = −k/m.
Последние 20% кадров каждой пружины отложены для test.
Точки test не участвуют в обучении. На test прогнозируем ускорения по известным X.
""")
    code(f"""
import base64, sys, types
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

package = types.ModuleType("lab4")
package.__path__ = []
sys.modules["lab4"] = package
for name, source in {modules!r}.items():
    module = types.ModuleType("lab4." + name)
    sys.modules[module.__name__] = module
    exec(compile(source, name + ".py", "exec"), module.__dict__)

from lab4.model import Policy
from lab4.objective import Evaluator
from lab4.experiment import contexts, read_cases, draw_matrix, update, show_results
from lab4.experiment import forecast_graphs, save_snapshot
from lab4.slideshow import write_slideshow

CASES = read_cases(base64.b64decode({encoded!r}), {metadata!r})
for case in CASES:
    print(case["name"], {{s: len(x) for s, (x, y) in case["splits"].items()}})
    print("Подбираемые параметры", ", ".join(case["parameter_names"]))
    print(case["reference"].formulas(case["outputs"], parameter_names=case["parameter_names"]))
print("Вход U-Net", contexts(CASES, CONTEXT_ROWS).shape)
""")
    cells[-1].metadata.update(jupyter={"source_hidden": True}, tags=["hide-input"])
    code("""
columns = 3
rows = (len(CASES) + columns - 1) // columns
fig, axes = plt.subplots(rows, columns, figsize=(18, 5 * rows), layout="constrained")
for case, ax in zip(CASES, axes.flat):
    draw_matrix(ax, case["reference"], case["outputs"], case["name"], measured=case["inputs"],
                parameter_names=case["parameter_names"])
for ax in list(axes.flat)[len(CASES):]:
    ax.set_visible(False)
plt.show()
""")
    md(r"""
## 2. Как предсказывается граф

1D U-Net обрабатывает таблицы параллельно и даёт по одному вектору на таблицу.
Внутри кандидата GRU последовательно выбирает операцию, первый аргумент и второй
аргумент для бинарных операций. SCALE выбирает выражение и один разрешённый
параметр из списка задачи. Сеть может использовать параметр в нескольких местах,
тогда МНК подбирает одно общее значение. Кандидат с линейно зависимыми столбцами
разных активных параметров на train получает статус невалидности.
Ссылки идут на предыдущие вершины. Маски SCALE, MUL, SQUARE, LOG и DIV сохраняют
линейность по весам. Последние K выражений автоматически соединяются с K выходами
в порядке наблюдаемых Y. При достижении MAX_OPS сборка тоже завершается.

В режиме CE учим с teacher forcing. Веса сети обновляются по средней
кросс-энтропии всех эталонных действий батча. В неё входят операция, аргументы,
слот для SCALE и STOP. После каждого решения GRU получает правильный токен.
При самостоятельном прогнозе GRU получает токен, который выбрала сама.

Если включён REINFORCE, делаем отдельный проход со свободной генерацией.
После генерации считаем $J=\lambda_1\mathrm{NMSE}+\lambda_2|E|
+\lambda_3\mathrm{KL}+\lambda_4 D_{\mathrm{graph}}$. МНК на train даёт веса,
ошибка для награды считается на validation. KL основана на двух оценках МНК на
фиксированном окне train. При интервенции зануляются выбранные X при прежнем Y.
Гауссовы ковариации берём из дизайна МНК и остатков. Это приближение, особенно
для зависимых временных наблюдений. KL сравнивает общие определимые слоты.
Численный минимум дисперсии для точного подгона задан в исходнике.

Структурный штраф сравнивает типизированные связи эталона и прогноза. Учитываются
позиции некоммутативных аргументов и идентичность именованных параметров.
Алгебраически эквивалентные формулы могут иметь разные оценки.
В режиме rank для REINFORCE используются ранги J внутри задачи.

Три режима стартуют с одной и той же инициализацией. В CE сеть получает эталонные
токены, в гибриде складываются CE и взвешенный REINFORCE, в RL сеть учится только
по награде завершённого графа. По умолчанию в награде обоих RL-прогонов есть
расстояние до эталона. LAMBDA_GRAPH = 0 убирает его из награды.
Списки параметров заданы по задачам заранее. У пружины и Дуффинга они различаются,
поэтому сравнение проверяет восстановление при известном пуле параметров.
""")
    code("""
import json
from datetime import datetime, timezone
from statistics import median

if not torch.cuda.is_available():
    raise RuntimeError("Включите GPU в настройках Kaggle перед запуском обучения")
if not RUN_MODES or len(set(RUN_MODES)) != len(RUN_MODES) or any(m not in REGIMES for m in RUN_MODES):
    raise ValueError("Укажите уникальные режимы из ce, hybrid, rl")
if UPDATES < 1 or CANDIDATES_PER_CASE < 2 or MAX_OPS <= max(len(c["reference"].nodes) for c in CASES):
    raise ValueError("Проверьте UPDATES, CANDIDATES_PER_CASE и MAX_OPS")
if UNET_WIDTH < 4 or UNET_WIDTH % 4 or KL_ROWS < 2:
    raise ValueError("UNET_WIDTH должен быть кратен 4, KL_ROWS не меньше 2")
if SNAPSHOT_EVERY < 1 or FRAME_INTERVAL_MS < 1:
    raise ValueError("Шаг сохранения и длительность кадра должны быть положительными")

device = torch.device("cuda")
torch.set_num_threads(1)
root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUT = root / datetime.now(timezone.utc).strftime("lab4_masked_%Y%m%d_%H%M%S_%f")
OUT.mkdir()
weights = (LAMBDA_NMSE, LAMBDA_EDGES, LAMBDA_KL, LAMBDA_GRAPH)
settings = dict(modes={key: REGIMES[key] for key in RUN_MODES}, seed=SEED, updates=UPDATES,
                weights=weights, reward_mode=REWARD_MODE, entropy_weight=ENTROPY_WEIGHT,
                candidates_per_case=CANDIDATES_PER_CASE, context_rows=CONTEXT_ROWS,
                max_ops=MAX_OPS, kl_rows=KL_ROWS, learning_rate=LEARNING_RATE,
                hidden=HIDDEN, unet_width=UNET_WIDTH, snapshot_every=SNAPSHOT_EVERY)
(OUT / "settings.json").write_text(json.dumps(settings, indent=2))
print(torch.cuda.get_device_name(0), "| результаты в", OUT)
histories = {}

with threadpool_limits(limits=1, user_api="blas"):
    for mode in RUN_MODES:
        lambda_ce, lambda_rl = REGIMES[mode]
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        policy = Policy(MAX_OPS, UNET_WIDTH, HIDDEN).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
        evaluators = [Evaluator(case, weights, KL_ROWS, INVALID_PENALTY) for case in CASES]
        folder = OUT / mode
        evolution = folder / "evolution"
        evolution.mkdir(parents=True)
        history = histories[mode] = []
        print(mode, "| CE", lambda_ce, "| REINFORCE", lambda_rl, flush=True)
        save_snapshot(evolution, 0, forecast_graphs(policy, CASES, CONTEXT_ROWS, device), CASES, evaluators)
        for i in range(1, UPDATES + 1):
            info = update(policy, optimizer, CASES, evaluators, rng, CONTEXT_ROWS,
                          CANDIDATES_PER_CASE, ENTROPY_WEIGHT, device, REWARD_MODE,
                          lambda_ce=lambda_ce, lambda_rl=lambda_rl)
            history.append(dict(step=i, **info))
            if i % SNAPSHOT_EVERY == 0 or i == UPDATES:
                graphs = forecast_graphs(policy, CASES, CONTEXT_ROWS, device)
                save_snapshot(evolution, i, graphs, CASES, evaluators)
                (folder / "history.json").write_text(json.dumps(history, indent=2))
            if i == 1 or i % 25 == 0 or i == UPDATES:
                details = []
                if lambda_ce:
                    details.append(f"CE {info['ce']:.4f}")
                if lambda_rl:
                    median_j = info["J_median"]
                    value = "—" if median_j is None else f"{median_j:.5g}"
                    details.append(f"валидных {info['valid']}/{info['count']} | медиана J батча {value}")
                print(f"{mode} {i:4d} | {' | '.join(details)} | {info['total_s']:.2f} с", flush=True)
        torch.save(policy.state_dict(), folder / "policy.pt")
        show_results(policy, CASES, evaluators, CONTEXT_ROWS, device, folder, plt, show_plots=False)
        typical = median(row["total_s"] for row in (history[2:] or history))
        print(f"{mode} | медиана {typical:.3f} с/шаг | 500 шагов ≈ {500 * typical / 60:.1f} мин")
""")
    md("""
## 3. Прогноз, смежность и проверка удаления

Доска сравнивает три режима на одной задаче. Слева текущий прогноз, справа
эталон. Выше показаны итоговые метрики всех режимов. Можно менять режим и задачу,
ставить воспроизведение на паузу, листать кадры и переключаться между графом
и матрицей смежности.

Каждые SNAPSHOT_EVERY обновлений сохраняем жадный прогноз на одном фиксированном
окне train. На кадре показываем структурное расстояние D, ошибку на validation,
число активных рёбер, KL и J, если оценка определена.
В полной матрице коричневым подписаны замаскированные входы и слоты. Они
видны на осях для сравнения, их столбцы пустые. Ячейка (i,j) означает ребро j → i.

На test применяем веса, подобранные на train. Аудит сравнивает удаления
входов сложения или вычитания после новой подгонки весов на train.
При сравнении KL используем общий определимый набор слотов в обоих графах.
Решение о сохранении пишется в отчёт. Аудит не запускает шаг оптимизатора.
""")
    code("""
from html import escape
from IPython.display import FileLink, HTML, display

dashboard = write_slideshow(CASES, OUT, RUN_MODES, interval_ms=FRAME_INTERVAL_MS)
display(FileLink(dashboard.relative_to(Path.cwd()) if dashboard.is_relative_to(Path.cwd()) else dashboard))
content = escape(dashboard.read_text(encoding="utf-8"), quote=True)
display(HTML(f'<iframe title="Сравнение режимов" sandbox="allow-scripts" '
             f'style="width:100%;height:900px;border:0" srcdoc="{content}"></iframe>'))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout="constrained")
for mode, history in histories.items():
    steps = [r["step"] for r in history]
    if REGIMES[mode][0]:
        axes[0].plot(steps, [r["ce"] for r in history], label=mode)
    if REGIMES[mode][1]:
        axes[1].plot(steps, [r["J_median"] for r in history], label=mode)
        axes[2].plot(steps, [r["valid"]/r["count"] for r in history], label=mode)
for ax, title in zip(axes, ("CE на эталоне", "Медиана J валидных кандидатов", "Доля валидных кандидатов")):
    ax.set(title=title, xlabel="Обновление")
    if ax.lines:
        ax.legend()
fig.savefig(OUT / "training.png", dpi=140)
plt.show()

from shutil import make_archive
archive = Path(make_archive(str(OUT), "zip", OUT))
display(FileLink(archive.relative_to(Path.cwd()) if archive.is_relative_to(Path.cwd()) else archive))
""")
    md("""
## Источники и границы пилота

- [U-Net, Ronneberger et al.](https://arxiv.org/abs/1505.04597)
- [Данные течения за цилиндром, PINNs](https://github.com/maziarraissi/PINNs)
- Синтетические таблицы control и mixed_polynomial из предыдущих запусков ЛР3.
- Две пружины симулированы с помощью solve_ivp, небольшим шумом дополнен только q_tt.

Пять задач служат проверкой пайплайна. Для оценки переноса на новые уравнения нужна
коллекция моделей и разбиение по моделям или независимым экспериментам.
В архиве Kaggle сохраняются веса, ход обучения, матрицы и последовательности шагов.
""")
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": False},
    })
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<lab4 cell>", "exec")
    nb.validate(notebook)
    path = HERE / "lab4_unet_masked_kaggle.ipynb"
    nb.write(notebook, path)
    return path


if __name__ == "__main__":
    print(build())
