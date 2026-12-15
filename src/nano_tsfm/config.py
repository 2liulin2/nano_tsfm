"""实验配置定义与 YAML 加载工具。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import yaml


@dataclass
class ModelConfig:
    p_in: int = 16
    p_out: int = 64
    norm_patches: int = 4
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.05
    quantiles: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class DataConfig:
    seq_len: int = 512
    missing_rate_max: float = 0.10
    val_samples: int = 128
    val_context_len: int = 384
    val_horizon: int = 128
    real_cache_dir: Optional[str] = None
    real_ratio: float = 0.70
    tsmixup_prob: float = 0.25


@dataclass
class TrainConfig:
    max_steps: int = 2000
    batch_size: int = 128
    lr: float = 1e-3
    min_lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 150
    grad_clip: float = 1.0
    use_amp: bool = True
    compile_model: bool = False
    num_workers: int = 2
    log_every: int = 50
    eval_every: int = 250
    save_every: int = 250
    output_dir: str = "outputs/colab_synth_fast"


@dataclass
class ExperimentConfig:
    experiment_name: str = "colab_synth_fast"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """从 YAML 文件加载强类型实验配置。"""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    model_raw = dict(raw.get("model", {}))
    if "quantiles" in model_raw:
        model_raw["quantiles"] = tuple(float(q) for q in model_raw["quantiles"])

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "experiment"),
        seed=int(raw.get("seed", 42)),
        model=ModelConfig(**model_raw),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
