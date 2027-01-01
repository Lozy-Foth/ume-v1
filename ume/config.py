"""Configuration schemas for Ume v1.

Every tunable lives in a dataclass and every run is described by a YAML file
under ``configs/``.  Keeping the schema in one place means the model, the data
pipeline and the trainer always agree on the same numbers.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


@dataclass
class ModelConfig:
    """Transformer architecture description."""

    name: str = "ume"
    vocab_size: int = 32768
    d_model: int = 1280
    n_layers: int = 24
    n_heads: int = 20
    n_kv_heads: int = 4
    d_ff: int = 4096
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if not (0 <= self.bos_token_id < self.vocab_size):
            raise ValueError("bos_token_id out of range")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class DataConfig:
    """Wikipedia ingestion settings."""

    repo_id: str = "wikimedia/wikipedia"
    repo_type: str = "dataset"
    dataset_config: str = "20231101.en"
    num_shards: int = 6
    min_chars: int = 200
    ascii_ratio_min: float = 0.90
    tokenizer_vocab_size: int = 32768
    tokens_per_shard: int = 1_048_576
    val_tokens: int = 1_048_576
    tokenizer_train_bytes: int = 400_000_000
    max_articles: int = 0  # 0 means unlimited

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class TrainConfig:
    """Optimisation schedule and run bookkeeping."""

    run_name: str = "ume-run"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    out_dir: str = "artifacts/checkpoints"
    seed: int = 1337
    max_steps: int = 1000
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.02
    warmup_steps: int = 0  # 0 derives the warmup from warmup_ratio
    max_minutes: float = 0.0  # wall clock budget, 0 means use max_steps
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    precision: str = "fp32"  # fp32 | bf16 | fp16
    gradient_checkpointing: bool = False
    eval_interval: int = 100
    log_interval: int = 10
    save_interval: int = 500
    num_threads: int = 0  # 0 lets torch decide
    init: str = "random"

    @property
    def effective_batch_tokens(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.model.max_seq_len

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "out_dir": self.out_dir,
            "seed": self.seed,
            "max_steps": self.max_steps,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "lr": self.lr,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_ratio": self.warmup_ratio,
            "warmup_steps": self.warmup_steps,
            "max_minutes": self.max_minutes,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "grad_clip": self.grad_clip,
            "precision": self.precision,
            "gradient_checkpointing": self.gradient_checkpointing,
            "eval_interval": self.eval_interval,
            "log_interval": self.log_interval,
            "save_interval": self.save_interval,
            "num_threads": self.num_threads,
            "init": self.init,
        }


def _deep_update(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_train_config(path: Path, overrides: Optional[Dict[str, Any]] = None) -> TrainConfig:
    """Build a :class:`TrainConfig` from a YAML file plus dotted overrides."""
    raw = load_yaml(Path(path))
    raw = _deep_update(raw, overrides or {})
    model = ModelConfig.from_dict(raw.pop("model", {}))
    data = DataConfig(**raw.pop("data", {}))
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    train_kwargs = {k: v for k, v in raw.items() if k in known}
    config = TrainConfig(model=model, data=data, **train_kwargs)
    config.model.validate()
    return config


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
