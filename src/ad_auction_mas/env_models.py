from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass(frozen=True)
class EnvModel:
    base_ctr: float
    slot_factors: Tuple[float, ...]
    rng: np.random.Generator

    def click_probability(self, slot: int, quality: float) -> float:
        p = self.base_ctr * float(self.slot_factors[slot]) * float(quality)
        return float(np.clip(p, 0.0, 1.0))

    def sample_clicks(self, p_click: float, impressions: int = 1) -> int:
        return int(self.rng.binomial(n=impressions, p=float(np.clip(p_click, 0.0, 1.0))))
