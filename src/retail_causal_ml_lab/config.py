"""Typed configuration with validation. Config is data, validated at the
boundary — bad values fail loudly at startup, not silently in week 40."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class LabConfig:
    n_stores: int = 60
    n_weeks: int = 52
    seed: int = 20261222
    noise_sd: float = 420.0
    n_estimators: int = 180
    learning_rate: float = 0.06
    max_depth: int = 3
    min_samples_leaf: int = 20
    conformal_alpha: float = 0.10
    gross_margin: float = 0.32
    promo_cost: float = 380.0

    def validate(self) -> "LabConfig":
        checks = [
            (5 <= self.n_stores <= 5000, "n_stores in [5, 5000]"),
            (8 <= self.n_weeks <= 520, "n_weeks in [8, 520]"),
            (self.noise_sd >= 0, "noise_sd >= 0"),
            (10 <= self.n_estimators <= 5000, "n_estimators in [10, 5000]"),
            (0 < self.learning_rate <= 1, "learning_rate in (0, 1]"),
            (1 <= self.max_depth <= 12, "max_depth in [1, 12]"),
            (self.min_samples_leaf >= 1, "min_samples_leaf >= 1"),
            (0 < self.conformal_alpha < 0.5, "conformal_alpha in (0, 0.5)"),
            (0 < self.gross_margin <= 1, "gross_margin in (0, 1]"),
            (self.promo_cost >= 0, "promo_cost >= 0"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(f"invalid config: {msg}")
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "LabConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "LabConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)
