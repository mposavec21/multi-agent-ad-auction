from __future__ import annotations
from typing import Dict, Any, Optional
from .agents_base import BaseAgent

class ReactiveAgent(BaseAgent):
    def __init__(
        self,
        *args,
        target_slot: int = 1,
        step: float = 0.15,
        min_bid: float = 0.01,
        max_bid: float = 10.0,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_slot = target_slot
        self.step = step
        self.min_bid = min_bid
        self.max_bid = max_bid
        self._current_bid = max(self.min_bid, min(self.state.value_per_click, self.max_bid))

    def bid(self, context: Dict[str, Any]) -> float:
        last_slot: Optional[int] = self.state.last_slot

        if last_slot is None:
            self._current_bid *= (1.0 + self.step)
        else:
            if last_slot > self.target_slot:
                self._current_bid *= (1.0 + self.step)
            elif last_slot < self.target_slot:
                self._current_bid *= (1.0 - self.step * 0.5)

        cap_by_value = max(self.min_bid, 2.0 * self.state.value_per_click)
        self._current_bid = min(self._current_bid, cap_by_value, self.max_bid)

        self._current_bid = min(self._current_bid, max(self.min_bid, self.state.budget))

        self._current_bid = max(self.min_bid, self._current_bid)
        self.state.last_bid = float(self._current_bid)
        return float(self._current_bid)
