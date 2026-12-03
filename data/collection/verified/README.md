# Пять подготовленных выборок для ЛР4

Каждый NPZ содержит разбиения train, validation и test. Столбцы и эталонные
графы определены в [verified_cases.py](../../prepare/verified_cases.py).
Коэффициенты графов подбираются по train.

| Файл | Происхождение и построение | Разбиение |
|---|---|---|
| [ns2d.npz](ns2d.npz) | Периодическое течение без внешней силы. Адвекция и лапласиан вычислены спектрально, цель — центральной разностью по времени. [Генератор](https://github.com/cfdgasman/equation-discovery/blob/71dfd9c58495f2b16f28c8928dd9076f9538736a/discovery/data.py) | Траектория seed 2 для train и validation, seed 3 для test. |
| [ns3d.npz](ns3d.npz) | Численный вихрь Тейлора–Грина на сетке 48³. Три компоненты баланса завихренности. [DNS-солвер](https://github.com/Eran-Rehani/navier-stokes-dns/tree/c2c1c5cca6c775ac5f5807820c312ea177cbe01d/viz) | Три последовательных непересекающихся временных окна. |
| [maxwell_frequency.npz](maxwell_frequency.npz) | Аналитические плоские волны в вакууме. Роторы оценены центральными разностями. [Параметры мод](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/analytic_benchmark.py) | Три пространственные полосы, действительная и мнимая части в отдельных строках. |
| [maxwell_time.npz](maxwell_time.npz) | Повтор двух траекторий PDEArena с сохранением соседних шагов. Первый опубликованный кадр каждой траектории сверен с исходным файлом. [Адаптер FDTD](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/maxwell_fdtd.py) | Два окна первой траектории и отдельная тестовая траектория. |
| [acoustic_weak.npz](acoustic_weak.npz) | Баланс давления усреднён гауссовым ядром по времени и пространству. В граф идут среднее (K) и потоки, взвешенные тем же (K). [Исходная траектория для train](../10_acoustic_maze.npz) · [Независимый test](https://github.com/Chessmatus/navie-stocks-aero/blob/249992218b119233b6f69ec60e2fdac20842b3f5/lab03/data/well_test_2.npz) | Два непересекающихся окна первой траектории и отдельная тестовая траектория. |

Для повторной генерации скачайте закреплённые версии источников из таблицы
в отдельную папку. Структура путей относительно неё следующая.

- `equation-discovery/discovery/data.py` из проекта cfdgasman.
- `navier-stokes-dns/viz/ns3d.py`, `diagnostics.py` и `scenarios.py` из проекта Eran-Rehani.
- `maxwell/maxwell_fdtd.py` из проекта gkarpeev. Для этой генерации требуется `fdtd==0.3.5`.
- `well_test_2.npz` из проекта Chessmatus.

Из корня ЛР4 для каждого имени выборки можно выполнить
`python -m tools.prepare_verified_sources ИМЯ --sources ПАПКА`.
Имена совпадают с именами файлов без расширения. Готовые таблицы уже включены.
Для обычной пересборки коллекции и запуска на Kaggle генераторы не нужны.
