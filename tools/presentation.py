"""Readable cells for the Lab 4 notebook shown at the defense."""

INTRO = r"""
# Лабораторная работа № 4. Прогноз структуры уравнения по наблюдениям

**Вариант 11 · U-Net для графа, MLP для наблюдений и авторегрессионный GRU.**

По таблице наблюдений $(X,Y)$ нейросеть строит вычислительный граф.
Затем на обучающей части оцениваем коэффициенты этого графа и проверяем,
как он описывает отложенные данные. По эталону отдельно оцениваем структуру.

**Запуск в Kaggle.** Включите GPU в настройках и выполните **Run All**.
Код и входные данные встроены. Настройки эксперимента находятся в разделе 4.
"""

TOPICS = r"""
## 1. Коллекция уравнений, данных и интервенций

Основная группа содержит **11 задач**. В ней четыре экспериментальные
записи, пять численных наборов и два аналитических. Для каждой задачи
проверяем ошибку эталонной структуры с коэффициентами, оценёнными на train.
Ещё три синтетические задачи служат контролями. Дополнительный эксперимент
включает 14 обучающих формул и шесть отложенных структур.

| № · Модель | Физическая запись | Что восстанавливает граф | Данные $X\to Y$ и источник | Что подбираем | Что зануляем |
|---|---|---|---|---|---|
| 1 · Навье–Стокс 2D | $\omega_t=\nu\Delta\omega-(\mathbf u\cdot\nabla)\omega$ | {{t01_ns2d_spectral}} | Два численных прогона, производная цели по соседним кадрам. [Спектральный генератор](https://github.com/cfdgasman/equation-discovery/blob/71dfd9c58495f2b16f28c8928dd9076f9538736a/discovery/data.py) | $\nu$ | $(\mathbf u\cdot\nabla)\omega\leftarrow 0$ |
| 2 · Баланс завихренности 3D | $\boldsymbol\omega_t=\nu\Delta\boldsymbol\omega+(\boldsymbol\omega\cdot\nabla)\mathbf u-(\mathbf u\cdot\nabla)\boldsymbol\omega$ | {{t02_ns3d_taylor_green}} | Численный вихрь Тейлора–Грина на сетке $48^3$. [3D DNS](https://github.com/Eran-Rehani/navier-stokes-dns/blob/c2c1c5cca6c775ac5f5807820c312ea177cbe01d/viz/ns3d.py) | Общую $\nu$ | $(\boldsymbol\omega\cdot\nabla)\mathbf u\leftarrow\mathbf 0$ |
| 3 · Частотный Максвелл | $\nabla\times H=i\omega\varepsilon_0 E$, $\nabla\times E=-i\omega\mu_0 H$ | {{t03_maxwell_plane_waves}} | Три аналитические волны в вакууме; роторы оценены разностями. [Аналитические моды](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/analytic_benchmark.py) | Константы вакуума заданы | $\nabla\times\mathbf E\leftarrow\mathbf 0$ |
| 4 · Временной Максвелл | $e_t=\varepsilon_r^{-1}(\nabla\times h)$, $h_t=-\nabla\times e$ | {{t04_maxwell_yee_steps}} | Две воспроизведённые траектории PDEArena, поля с соседних шагов Yee. [Солвер](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/maxwell_fdtd.py) | $1/\varepsilon_r$ | $\nabla\times\mathbf e\leftarrow\mathbf 0$ |
| 5 · Пружина с затуханием | $\ddot q=k_1q+d\dot q$ | {{t05_spring_measurement}} | Измерения. Положение и скорость → ускорение тележки. [Schmidt и Lipson](https://doi.org/10.1126/science.1165893) | $k_1=-k/m$, $d=-c_d/m$ | $\dot q\leftarrow 0$ |
| 6 · RLC в частотной области | $Z=R_0+R_1/(1+i\omega\tau)+i\omega L$ | {{t06_rlc_measurement}} | Измерения. $\omega\tau$ и масштабированная $\omega$ → действительная и мнимая части импеданса. [Circuit1](https://github.com/minashkinvladislav/RLC.lab) | $R_0,R_1,L$ при $\tau$, оценённой на train | $x_L\leftarrow 0$ |
| 7 · Гиперупругость Йео | $P=C_{10}B_1+C_{20}B_2+C_{30}B_3$ | {{t07_yeoh_measurement}} | Измерения. Базис по деформациям → напряжение. [Treloar](https://github.com/LivingMatterLab/CANN) | $C_{10},C_{20},C_{30}$ | $B_3\leftarrow 0$ |
| 8 · Волновое уравнение | $u_{tt}=c^2(u_{xx}+u_{yy}+u_{zz})$ | {{t08_single_wave}} | [Генератор Meshkov](https://github.com/VseMeshkov/WavePropagation), 300 кадров. Берём каждый второй пространственный узел. | Общий $c^2$ | $u_{zz}\leftarrow 0$ |
| 9 · Маятник с затуханием | $\ddot\theta=-a\sin\theta-d\dot\theta$ | {{t09_pendulum_measurement}} | [Schmidt и Lipson](https://doi.org/10.1126/science.1165893), 556 строк. Угол и угловая скорость → угловое ускорение из архива авторов. | $a$, $d$ | $\dot\theta\leftarrow 0$ |
| 10 · Акустический лабиринт | $\overline{p_{tt}}=\overline{K(F_x+F_y)}$, $F_i=\partial_i(\rho^{-1}\partial_i p)$ | {{t10_acoustic_averaged}} | Локальные средние, одинаковое гауссово ядро по обе стороны баланса. [Отдельная тестовая траектория](https://github.com/Chessmatus/navie-stocks-aero/blob/249992218b119233b6f69ec60e2fdac20842b3f5/lab03/data/well_test_2.npz) | Материалы заданы | $\widetilde F_y\leftarrow 0$ |
| 11 · Уравнение состояния Эйлера | $p=(\gamma-1)(E-(m_x^2+m_y^2)/(2\rho))$ | {{t11_euler_eos_published}} | Численная симуляция. Плотность, импульс и энергия → давление. [The Well Euler](https://polymathic-ai.org/the_well/datasets/euler_multi_quadrants_openBC/) | $\gamma-1$ | $m_y\leftarrow 0$ |

В столбце «Что восстанавливает граф» приведены эталонные выражения
в именах столбцов, которые видит сеть. GRU выбирает входы и операции.
Значения коэффициентов в формулах подбирает МНК.

| Синтетическая контрольная задача | Что восстанавливает граф | Что зануляем |
|---|---|---|
| Баланс завихренности с силой | {{t01_vorticity}} | $(\nabla\times\mathbf f)_z\leftarrow 0$ |
| Пружина с известными коэффициентами | {{t05_spring}} | $\dot q\leftarrow 0$ |
| Суперпозиция трёх волн | {{t08_wave}} | $u_{zz}\leftarrow 0$ |

**Как читать интервенцию.** На одном окне train оцениваем параметры проверяемого
графа, затем зануляем указанные столбцы $X$ при тех же $Y$ и повторяем МНК.
KL сравнивает гауссовы оценки на общем определимом подвекторе коэффициентов.
Среднее берём из МНК, ковариацию оцениваем по матрице признаков и остаткам.
В обеих подгонках структура графа фиксирована. Зануление служит вычислительной абляцией.

В задаче RLC два входа определены как $x_L=10^{-5}\omega$ и $x_\tau=\omega\tau$.
Зануляем только $x_L$, сохраняя исходные $x_\tau$ и наблюдения $Z$.

$$
\widehat Z=R_0+\frac{R_1}{1+i\,x_\tau}+i\,L_{\mathrm{scaled}}x_L
\quad\xrightarrow{x_L\leftarrow 0}\quad
\widehat Z^{(0)}=R_0^{(0)}+\frac{R_1^{(0)}}{1+i\,x_\tau}.
$$

$R_0^{(0)}$ и $R_1^{(0)}$ — коэффициенты повторной подгонки. KL сравнивает
оценки $(R_0,R_1)$ до и после зануления.

Часть производных и составных членов подготовлена заранее.
"""

EQUATIONS = r"""
### Уравнения из исходных работ и их запись для графа

Таблица выше связывает формулы с наблюдениями и показывает, какие столбцы
получает сеть. Ниже записаны сами модели и переходы к тем выражениям,
которые восстанавливает граф ЛР4.

**1. Навье–Стокс 2D.** Периодическое течение без внешней силы.
На вход идут спектрально вычисленные адвекция и лапласиан, цель —
временная разность соседних кадров завихренности.

**2. Навье–Стокс 3D.** В численном вихре Тейлора–Грина рассчитываем те же
члены баланса, включая растяжение вихря. У графа три выхода и одна общая вязкость.

**3. Частотный Максвелл.** Поля заданы аналитически как сумма трёх волн одной
частоты. В безразмерных координатах цели равны $iE$ и $iH$. Входы — численные
роторы, действительные и мнимые части помещены в разные строки.

**4. Временной Максвелл.** Для $e_t$ берём ротор $h$ перед обновлением
электрического поля. Для $h_t$ берём ротор уже обновлённого $e$.
Цели — соответствующие разности полей за один шаг Yee.

**5. Пружина с затуханием · тележка Schmidt–Lipson.**

$$
m\ddot q+c_d\dot q+kq=0
\quad\Longrightarrow\quad
\ddot q=k_1q+d\dot q,\qquad k_1=-k/m,\quad d=-c_d/m .
$$

Положение и скорость идут на вход графа. Цель — измеренное ускорение.

**6. RLC-цепь · Circuit1.** Комплексный импеданс выбранной классической
схемы зависит от частоты.

$$
Z(\omega)=R_0+i\omega L+\frac{R_1}{1+i\omega R_1C_1}.
$$

Два выхода получаются из действительной и мнимой частей импеданса при $\tau=R_1C_1$.

$$
\operatorname{Re}Z=R_0+\frac{R_1}{1+(\omega\tau)^2},\qquad
\operatorname{Im}Z=\omega L-\frac{R_1\omega\tau}{1+(\omega\tau)^2}.
$$

$\tau$ оценивается на train перед построением таблицы. Для выбранного
графа МНК подбирает $R_0,R_1,L$ с учётом масштаба частоты.

**7. Гиперупругость Йео · Treloar.** Энергия несжимаемого материала задаётся выражением

$$
W=\sum_{j=1}^{3} C_{j0}(I_1-3)^j .
$$

После дифференцирования энергии и учёта режима нагрузки номинальное
напряжение записывается как $P=\sum_{j=1}^3 C_{j0}B_j$. Например, при
одноосном растяжении $\lambda$

$$
I_1=\lambda^2+2/\lambda,\qquad
B_j=2j(\lambda-\lambda^{-2})(I_1-3)^{j-1}.
$$

На вход графа поступают $B_j$, вычисленные из измеренного растяжения.

**8. Волновое уравнение · Meshkov.** Общая запись $u_{tt}=c^2\Delta u+f$.
В выбранном однородном прогоне $f=0$.

$$
u_{tt}=c^2(u_{xx}+u_{yy}+u_{zz}).
$$

Входы графа — три пространственные производные. Общий коэффициент $c^2$
подбирается по данным.

**9. Маятник с затуханием · измерения Schmidt и Lipson.** Берём запись
реального маятника. Столбцы `q` и `q_t` обозначают угол
$\theta$ и угловую скорость $\dot\theta$. Цель `q_tt` —
угловое ускорение $\ddot\theta$.

$$
\ddot\theta=-a\sin\theta-d\dot\theta.
$$

Синус строится внутри графа. МНК подбирает два знаковых коэффициента
`gravity` и `damping`, равные $-a$ и $-d$ в этой записи.
Первые 333 строки отведены под train, следующие 111 — под validation,
последние 112 — под test. При интервенции зануляем $\dot\theta$,
сохраняя угол и целевое ускорение. В сравнении KL остаётся коэффициент
при $\sin\theta$.

**10. Акустический лабиринт.** Цель — локальное среднее $\overline{p_{tt}}$.
В таблице хранятся $\overline K$ и взвешенные потоки
$\widetilde F_i=\overline{K F_i}/\overline K$. Поэтому граф сохраняет вид
$\overline{p_{tt}}=\overline K(\widetilde F_x+\widetilde F_y)$.
Train, validation и отдельная тестовая траектория сглаживаются независимо.

**11. Эйлер · The Well Euler OpenBC.** Исходная работа использует балансы
массы, импульса и полной энергии.

$$
\rho_t+\nabla\cdot\mathbf m=0,\qquad
\mathbf m_t+\nabla\cdot(\mathbf m\otimes\mathbf u+pI)=0,\qquad
E_t+\nabla\cdot((E+p)\mathbf u)=0 .
$$

Граф ЛР4 восстанавливает уравнение состояния.

$$
p=(\gamma-1)\left(E-\frac{m_x^2+m_y^2}{2\rho}\right),\qquad
\mathbf m=\rho\mathbf u .
$$

Входы — $\rho,m_x,m_y,E$, выход — $p$, параметр МНК — $\gamma-1$.
"""

GRAPH = r"""
## 2. Эталонный граф и его матрица смежности

На примере маятника $\ddot q=-a\sin q-d\dot q$. Узел `SIN` вычисляет
синус угла. Два узла `SCALE` задают множители, а `ADD` соединяет
слагаемые перед выходом $\ddot q$.
Символические коэффициенты — отдельные источники рёбер. Их значения оценивает
МНК после построения графа.

В матрице $A_{ij}=1$ означает ребро $j\to i$. Столбец — источник,
строка — получатель. Например, строка `SIN` связана со столбцом `q`.
Ниже показан компактный вид для маятника. На доске можно выбрать любую задачу
и переключаться между графом, компактной и полной матрицами. Полная матрица
показывает и зарезервированные входы. Выбор на доске относится к просмотру.
Набор задач для обучения задаётся в разделе 4.
"""

GRAPH_CODE = '''
from IPython.display import display

DEMO_CASE = "t09_pendulum_measurement"
demo = next(case for case in ALL_CASES if case["name"] == DEMO_CASE)
reference = demo["reference"]
print(*reference.formulas(demo["outputs"], parameter_names=demo["parameter_names"]), sep="\\n")

fig, (graph_axis, matrix_axis) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
draw_dag(graph_axis, reference, demo["outputs"], demo["parameter_names"])
draw_matrix(matrix_axis, reference, demo["outputs"], "Компактная матрица смежности",
            live_only=True, parameter_names=demo["parameter_names"])
plt.show()
'''

INPUT = r"""
## 3. Таблица, которую получает сеть

Сначала покажем первые строки исходного train. В примере `q` и `q_t` — это
$X$, а `q_tt` — это уже наблюдавшееся $Y$. По таким парам сеть определяет
структуру модели. В тесте сравниваем прогноз ускорения с отложенным $Y$.

Ниже — тот же фрагмент после кодирования. На каждый из $D$ общих столбцов есть
три канала со значением, признаком наличия и признаком выхода. Значения нормируются
статистиками train для входа в MLP. МНК работает в исходных единицах.
Для чужого входа `u` записываются значение 0 и признак наличия 0.
Для измеренного нуля признак наличия был бы 1.
"""

INPUT_CODE = '''
import pandas as pd

x, y = demo["splits"]["train"]
columns = [INPUTS.index(name) for name in demo["inputs"]]
names = [f"X · {name}" for name in demo["inputs"]] + [f"Y · {name}" for name in demo["outputs"]]
display(pd.DataFrame(np.column_stack((x[:5, columns], y[:5])), columns=names).round(5))

preview = contexts([demo], 24)[0]
shown = ("q", "q_t", "q_tt", "u")
channel_types = ("значение", "есть в данных", "выход")
encoded = {}
for name in shown:
    column = COLUMNS.index(name)
    for i, channel_type in enumerate(channel_types):
        encoded[(name, channel_type)] = preview[i * len(COLUMNS) + column, :5]
display(pd.DataFrame(encoded).round(4))
'''

NETWORK = r"""
### От таблицы к графу

1. **MLP для данных.** Таблица каждого задания имеет форму `[3D, N]`.
   При `row_mlp` одна MLP применяется ко всем строкам наблюдений. Среднее,
   разброс и максимум берутся по обучаемым представлениям строк. Из них
   получаем один вектор размером `config.hidden`. Перестановка наблюдений
   сохраняет этот код. Связи столбцов осваиваются через обучение весов MLP.
2. **2D U-Net частичного графа.** Перед выбором следующей операции кодируем
   только уже завершённые вершины. Тензор содержит раздельные каналы для
   первого, второго и единственного аргументов. На диагонали отмечаем типы
   вершин и доступные источники. На первом шаге в тензоре есть источники,
   а рёбер ещё нет. [Архитектура U-Net](https://arxiv.org/abs/1505.04597)
3. **GRU.** Контекст таблицы задаёт начальное состояние GRU. Перед каждым
   новым узлом объединяем контексты данных и графа через `torch.cat`.
   Полносвязный слой `fuse_context` преобразует их в один вход для GRU.
   Затем головы последовательно выбирают операцию и её аргументы.
   При `SCALE` второй аргумент является именованным коэффициентом.
   U-Net графа запускается один раз перед выбором операции. Следующая
   смежность создаётся после записи завершённой вершины.
4. **Маски.** Перед выбором запрещённые логиты заменяются на $-\infty$.
   Разрешены входы своей задачи, допустимые константы и уже построенные
   вершины. Для `SCALE` доступен только набор подбираемых коэффициентов задачи.
   Маски одинаковы при обучении и прогнозе. Маски операций и аргументов
   сохраняют линейность по коэффициентам. Ссылки только на предыдущие
   вершины гарантируют отсутствие циклов.
5. **Выход и коэффициенты.** Последние $K$ построенных выражений при `STOP`
   образуют $K$ выходов в порядке столбцов $Y$. МНК оценивает значения
   использованных коэффициентов. Для одного параметра, появившегося в
   нескольких ветках, подбирается одно общее значение.

Производные, роторы и выбранные члены PDE подаются готовыми столбцами.
Вычислительный граф показывает, как из этих величин строится правая часть.
"""

CONFIG = """
## 4. Конфигурация эксперимента

Для быстрого прогона поставьте `updates=25`. По умолчанию `group="all"`
включает все 14 базовых задач. `"lab1"` выбирает 11 основных задач, `"controls"`
выбирает три контрольные, `"measured"` — четыре экспериментальные. `"synthetic"`
выбирает три синтетические контрольные задачи базовой коллекции.
При `synthetic_experiment=True` к выбранной группе добавляются 14
синтетических таблиц. Шесть отложенных структур оцениваются отдельно.
"""

CONFIG_AFTER = '''
CASES, additional_validation = prepare_cases(ALL_CASES, config, (SYNTHETIC_TRAIN, SYNTHETIC_VAL))
print("Обучающих задач", len(CASES), "· отложенных структур", len(additional_validation))

probe = UNetGRU(
    config.max_ops, config.unet_width, config.hidden,
    graph_unet_width=config.graph_unet_width,
    data_encoder=config.data_encoder,
    context_rows=config.context_rows,
    table_layers=config.table_layers,
).eval()
table = torch.from_numpy(contexts(CASES, config.context_rows))
with torch.no_grad():
    state = probe.encoder(table)
print("Таблицы [задачи, каналы, строки]", tuple(table.shape))
print("Кодировщик таблицы", config.data_encoder)
print("Начальные состояния GRU", tuple(state.shape))
if probe.graph_encoder is not None:
    from lab4_core.network.graph_unet import GRAPH_CHANNELS
    print("Тензор частичного графа [каналы, строки, столбцы]",
          (len(GRAPH_CHANNELS), probe.graph_encoder.size, probe.graph_encoder.size))
print("Общих столбцов", len(COLUMNS))
print("Строки примера пружины", {split: len(x) for split, (x, y) in demo["splits"].items()})
del probe, table, state
'''

GRAPH_DISTANCE = r"""
Пусть $E(G)$ и $E(G_*)$ — множества типизированных рёбер прогнозируемого
и эталонного графов. Расхождение структуры вычисляем по формуле

$$
D_{\mathrm{graph}}(G,G_*)
=\frac{|E(G)\triangle E(G_*)|}{\max\!\left(1,\,|E(G)\cup E(G_*)|\right)}.
$$

В числителе — лишние и пропущенные рёбра, в знаменателе — все уникальные
рёбра из обоих графов. При полном совпадении $D_{\mathrm{graph}}=0$.
В оценку кандидата $J$ входит $\lambda_4 D_{\mathrm{graph}}$, где $\lambda_4$
задаётся параметром `lambda_graph` (в этом опыте $0{,}5$).
"""

TRAINING = r"""
## 5. Обучение и функция потерь

| Режим | Как обновляется нейросеть |
|---|---|
| CE | Сравниваем выбор каждой головы с эталонным токеном. При обучении следующий шаг получает эталонный токен. |
| CE + REINFORCE | Складываем CE и REINFORCE с их весами с первого шага. |
| RL | Генерируем графы по собственным решениям сети, обучаемся по награде завершённого графа. |

Во всех режимах одинаковая начальная инициализация. Для REINFORCE сначала
подбираем веса графа на train, затем оцениваем его:

$$
J
=\lambda_1\frac{\mathrm{MSE}_{val}}{\operatorname{mean}(Y_{train}^2)}
+\lambda_2\cdot\text{число активных рёбер}
+\lambda_3 D_{\mathrm{KL}}
+\lambda_4 D_{\mathrm{graph}}.
$$
""" + GRAPH_DISTANCE + r"""

По умолчанию награды задаются рангами $J$ внутри каждой задачи. Чем меньше $J$,
тем выше награда. REINFORCE увеличивает вероятность последовательностей действий
с наградой выше средней награды остальных кандидатов по этой задаче.
Энтропийный бонус поддерживает разнообразие действий.
Формулы с разной структурой иногда описывают одинаковую зависимость.
Эталон входит в награду гибридного и RL-режима при $\lambda_4>0$.
Для опыта с наградой только по данным и регуляризаторам задайте
`lambda_graph=0`.

Ниже сравниваем эталонные графы с нулевым прогнозом на validation.
Если у нулевого графа меньше $J$, разберитесь, какая составляющая лосса
перевешивает точность для этой задачи. Затем запускаем
обучение. Обратное распространение проходит от CE и/или REINFORCE через GRU
до полносвязного кодировщика таблицы и 2D U-Net графа. Численный подбор МНК
используется для оценки графа и награды.
"""

BASELINE_CODE = """
weights = config.weights
baseline = []
with threadpool_limits(limits=1, user_api="blas"):
    for case in CASES:
        evaluator = Evaluator(case, weights, config.kl_rows, config.invalid_penalty)
        score = evaluator.evaluate(case["reference"])
        zero = evaluator.zero_baseline()
        baseline.append({"Задача": case["title"], "NMSE эталона": score.get("nmse"),
                         "KL эталона": score.get("kl"),
                         "J эталона": score["J"], "J нуля": zero["J"],
                         "Причина": score.get("reason", "")})
display(pd.DataFrame(baseline))
"""

LOSSES = """
## 6. Графики обучения

CE измеряется на последовательности эталонных действий. Медиана $J$ и доля
валидных графов относятся к текущему батчу REINFORCE. Сравнение точности и
структуры **между всеми режимами** проводится по самостоятельным прогнозам
на одинаковых сохранённых шагах, которые видны в следующем разделе.
В логе отдельно показаны нулевые прогнозы среди валидных и число задач,
где кандидаты получили разные награды. Если все кандидаты задачи получили
одинаковую награду, она даёт нулевой сигнал преимущества на этом шаге.
"""

RESULTS = r"""
## 7. Результаты и как их читать

Слева на доске прогноз, справа эталон. Выберите задачу и режим. Каждый кадр —
жадный прогноз по одному и тому же фиксированному окну train. Снимки делаются
до первого обновления, затем через `snapshot_every` шагов и в конце.
Настройка воспроизведения задаёт 2 секунды на кадр.

**Как оцениваем результат.** Сначала смотрим $D_{\mathrm{graph}}$ и формулу.
Затем смотрим MSE на test. Веса для неё оценены на train. Низкая MSE сама
по себе оставляет вопрос о совпадении структуры открытым.
В этой работе test содержит отложенные наблюдения тех же уравнений.

**Удаление ветви.** Для итогового графа проверяем отдельные ветви сложения
и вычитания. После удаления заново оцениваем параметры и сравниваем ошибку,
число рёбер и KL на общем определимом подвекторе. Ветвь можно убрать, если
число рёбер уменьшается, взвешенная сумма трёх критериев не увеличивается,
рост MSE укладывается в 2% исходного значения, а рост KL — в 0.05. Если KL
для сравнения не определена, решение помечается как неопределённое.
Аудит сохраняется в `predictions.json` и служит отдельным анализом.

Таблица под доской показывает финальные метрики на одной задаче. В ZIP
также сохраняются снимки, итоговые формулы и веса, матрицы смежности и
графики «наблюдение — прогноз».
"""

SUMMARY_CODE = '''
from IPython.display import Image

if OUT is None:
    raise RuntimeError("Сначала успешно выполните ячейку обучения")
summary_case = DEMO_CASE if any(case["name"] == DEMO_CASE for case in run_cases) else run_cases[0]["name"]
comparison = []
for mode in run_config.modes:
    folder = OUT / mode
    final = json.loads((folder / "predictions.json").read_text())
    row = next(item for item in final if item["case"] == summary_case)
    last_frame = json.loads((folder / "evolution" / f"step_{run_config.updates:06d}.json").read_text())
    snapshot = next(item for item in last_frame["cases"] if item["case"] == summary_case)
    comparison.append({
        "Режим": mode, "D графа": row["structure_distance"],
        "MSE validation": snapshot["metrics"]["mse"], "Рёбра": snapshot["metrics"]["edges"],
        "KL": snapshot["metrics"]["kl"], "MSE test": row.get("test_mse"),
        "Примечание": row.get("test_reason") or snapshot["metrics"].get("reason") or "",
    })
print("Итоговое сравнение для задачи", summary_case)
display(pd.DataFrame(comparison).round(6))

for mode, metrics in zip(run_config.modes, comparison):
    print(mode, "| наблюдение и прогноз на test")
    image = OUT / mode / f"{summary_case}_test.png"
    if image.exists():
        display(Image(filename=str(image), width=620))
    else:
        print(metrics["Примечание"])
'''


ASSIGNMENT = r"""
## 8. Сверка с заданием преподавателя

| Пункт из задания | Где это видно в работе |
|---|---|
| 11 выборок и эталонная структура | В текущем прогоне 11 основных задач с эталонами и три синтетических контроля. Происхождение каждой выборки указано в разделе 1. Четыре из 11 задач основаны на физических измерениях. |
| Пункт 11 · U-Net | Схема в начале и раздел 3 показывают, как 2D U-Net кодирует частичный граф в цикле GRU. Таблица наблюдений поступает в полносвязный кодировщик. |
| Интервенции и критерий удаления | Перечень зануляемых столбцов есть в разделе 1. В разделах 5 и 7 объяснены KL и критерий удаления ветви после повторной подгонки коэффициентов. |
| Точность, сложность и устойчивость | Раздел 5 описывает все три члена целевой функции, отдельно указан структурный штраф. |
| Обучение на коллекции и прогноз | Ячейки раздела 5 запускают обучение на выбранной группе. Для полного эксперимента выбирается `group="all"`. |
| Графы, смежность, параметры и аппроксимация | Раздел 2 показывает эталоны, разделы 6–7 строят кривые, последовательность прогнозов, метрики, коэффициенты и графики «наблюдение — прогноз». |
| Воспроизводимый и читаемый код | В `main.py` виден ход эксперимента от загрузки данных до архива. `train.py` содержит обучение и проверку, которые вызывает и ноутбук. |
| Источники и повторный запуск | Ссылки на источники указаны в разделе 1. Встроенные копии подготовленных таблиц позволяют работать в Kaggle без HTTP-загрузки во время прогона. |
| Презентация и устный доклад | Для демонстрации подготовлены схема и две доски. Итоговый доклад составляется по результатам полного прогона. |

Основание для сверки — задание «Лабораторная работа № 4», разделы
«Требования к лабораторным работам» и «Что делаем». Для защиты сохраните
выполненный прогон с итоговыми графиками и выводом по выбранным задачам.

**Применение ИИ.** Codex помог разложить код по модулям, собрать ноутбук,
нарисовать схему и сверить постановку с PDF. Основные запросы
«должна быть папка данные», «отдельно должна быть U-Net GRU» и
«интерактивная доска выбора графа и выбора матрицы смежности».
Для чтения задания использовался навык работы с PDF.
"""


SYNTHETIC_VALIDATION = r"""
### Перенос на новые синтетические структуры

Используем абстрактные входы $x,y$ и выход $f$. Пары $(x,y)$ сэмплируем
независимо, а $f$ вычисляем по заданной формуле с небольшим шумом.

Для обучения подготовлены 14 разных структур, по одной таблице на каждую.
В каталоге выше есть линейные зависимости, произведения, квадраты,
логарифмы и дроби. Столбцы и маски параметров у всех таблиц одинаковые.
Шесть эталонных графов из строк **Holdout** исключены из обновлений CE и RL.
Два простых примера проверяют, сможет ли сеть собрать отдельно умножение
$f=xy$ и цепочку «вычитание, квадрат, масштабирование» для $f=a(x-y)^2$.

При прогнозе сеть получает окно строк $(x,y,f)$ новой задачи и строит граф
с пустого состояния. Если граф содержит коэффициенты, МНК оценивает их на
калибровочной части. Затем сравниваем структуру с эталоном и считаем ошибку
на отдельном test. Нулевое $D$ означает совпадение графов по принятой
канонической записи. Низкая MSE показывает численное совпадение на данных
и возможна также для эквивалентных выражений с другим графом.

На доске выберите задачу с пометкой **holdout**, чтобы посмотреть прогноз
и эталон на сохранённых шагах. Доска показывает жадное декодирование.
По умолчанию отчёт оценивает самостоятельный жадный граф. При положительном
`holdout_candidates` после обучения можно включить отдельный эксперимент.
Тогда из предложений сети выбирается граф по NMSE на validation со штрафом
за число рёбер. В отчёте сохраняются оба результата. Эталонный граф и test
используются при итоговой оценке.
"""

SYNTHETIC_VALIDATION_CODE = '''
if OUT is None:
    raise RuntimeError("Сначала выполни обучение")

if heldout:
    from lab4_core.network.graph import Graph

    summary = []
    overview = []
    columns = min(3, len(heldout))
    rows = (len(heldout) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.2 * rows),
                             squeeze=False, layout="constrained")
    panels = list(zip(axes.flat, heldout))
    for mode in run_config.modes:
        folder = OUT / mode
        snapshots = [json.loads(path.read_text()) for path in sorted((folder / "evolution").glob("step_*.json"))]
        test = {item["case"]: item for item in json.loads((folder / "predictions.json").read_text())}
        final = {item["case"]: item for item in snapshots[-1]["cases"]}
        for split, jobs in (("Train", [c for c in run_cases if c.get("group") == "synthetic_train"]),
                            ("Holdout", heldout)):
            predictions = [final[c["name"]] for c in jobs]
            structures = set()
            for item in predictions:
                graph = item["graph"]
                restored = Graph(tuple(map(tuple, graph["nodes"])), tuple(graph["roots"]))
                structures.add(frozenset(restored.signature_edges()))
            overview.append({"Режим": mode, "Выборка": split, "Задач": len(jobs),
                             "Разных жадных графов": len(structures),
                             "Совпадений с эталоном": sum(p["structure_distance"] == 0 for p in predictions)})
        for ax, case in panels:
            name = case["name"]
            title = case["title"].split(" · ")[-1]
            forecasts = [next(item for item in snapshot["cases"] if item["case"] == name)
                         for snapshot in snapshots]
            ax.plot([snapshot["step"] for snapshot in snapshots],
                    [item["structure_distance"] for item in forecasts], marker="o", label=mode)
            ax.set(title=title, xlabel="Шаг обучения", ylabel="D графа", ylim=(-0.05, 1.05))
            last = forecasts[-1]
            row = {
                "Задача": title, "Режим": mode, "Декодирование": "Жадное",
                "D графа": last["structure_distance"],
                "MSE validation": last["metrics"]["mse"], "MSE test": test[name].get("test_mse"),
                "Эталон": case["description"],
                "Прогноз": test[name].get("formulas", last["formulas"])[0],
                "Статус": test[name].get("test_reason") or last["metrics"].get("reason") or "Граф вычисляется",
            }
            summary.append(row)
            alternative = test[name].get("validation_search")
            if alternative:
                summary.append({
                    **row, "Декодирование": "Выбор на validation",
                    "D графа": alternative["structure_distance"],
                    "MSE validation": alternative["validation_mse"], "MSE test": alternative.get("test_mse"),
                    "Прогноз": alternative.get("formulas", ["—"])[0],
                    "Статус": alternative.get("test_reason", "Граф вычисляется"),
                })
    for ax, _ in panels:
        ax.legend()
    for ax in list(axes.flat)[len(heldout):]:
        ax.set_visible(False)
    fig.savefig(OUT / "synthetic_validation.png", dpi=150)
    plt.show()
    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame(overview))
        display(pd.DataFrame(summary))
else:
    print("Синтетическая проверка отключена в конфиге.")
'''
