"""Параметры эксперимента и веса лоссов для каждого режима."""

from dataclasses import dataclass, field


@dataclass
class Config:
    group: str = "all"
    modes: tuple[str, ...] | list[str] | str = ("ce", "hybrid", "rl")
    updates: int = 150
    candidates: int = 4
    context_rows: int = 24
    max_ops: int = 22
    hidden: int = 128
    data_encoder: str = "row_mlp"
    table_layers: int = 3
    unet_width: int = 16
    graph_unet_width: int = 4
    synthetic_experiment: bool = True
    holdout_candidates: int = 0
    learning_rate: float = 3e-4
    seed: int = 17
    lambda_nmse: float = 1.0
    lambda_edges: float = 0.002
    lambda_kl: float = 1e-6
    lambda_graph: float = 0.5
    kl_rows: int = 256
    entropy_weight: float = 0.05
    invalid_penalty: float = 20.0
    reward_mode: str = "rank"
    snapshot_every: int = 25
    frame_interval_ms: int = 2000
    regimes: dict = field(default_factory=lambda: {
        "ce": (1.0, 0.0), "hybrid": (1.0, 0.1), "rl": (0.0, 1.0),
    })

    def __post_init__(self):
        if self.data_encoder not in {"row_mlp", "relation_mlp", "mlp", "unet1d"}:
            raise ValueError("Неизвестный кодировщик таблицы data_encoder")
        if self.table_layers < 1:
            raise ValueError("table_layers должно быть положительным")
        if self.data_encoder == "unet1d" and (self.context_rows < 4 or self.context_rows % 4):
            raise ValueError("Старый 1D U-Net требует context_rows, кратное четырём")
        if self.graph_unet_width < 0:
            raise ValueError("graph_unet_width должен быть неотрицательным")
        self.modes = (self.modes,) if isinstance(self.modes, str) else tuple(self.modes)
        allowed = {"ce", "hybrid", "rl"}
        if not self.modes or set(self.modes) - allowed:
            raise ValueError('Выберите modes из "ce", "hybrid", "rl", например modes=("rl",)')
        missing = [mode for mode in self.modes if mode not in self.regimes]
        if missing:
            raise ValueError("Укажите в regimes веса CE и REINFORCE для: " + ", ".join(missing))

    @property
    def weights(self):
        return self.lambda_nmse, self.lambda_edges, self.lambda_kl, self.lambda_graph
