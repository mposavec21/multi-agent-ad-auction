from __future__ import annotations
from typing import Dict, Any
from .agents_base import BaseAgent

class TruthfulAgent(BaseAgent):

    def bid(self, context: Dict[str, Any]) -> float:
        v = self.state.value_per_click
        b = min(v, max(0.01, self.state.budget))
        self.state.last_bid = float(b)
        return float(b)
