from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class AgentState:
    agent_id: int
    value_per_click: float
    quality: float
    budget: float

    last_bid: float = 0.0
    last_slot: Optional[int] = None
    last_cpc: float = 0.0
    last_clicks: int = 0
    last_reward: float = 0.0

class BaseAgent:
    def __init__(self, state: AgentState) -> None:
        self.state = state

    @property
    def id(self) -> int:
        return self.state.agent_id

    def bid(self, context: Dict[str, Any]) -> float:
        raise NotImplementedError

    def observe(self, outcome: Dict[str, Any]) -> None:
        self.state.last_slot = outcome.get("slot")
        self.state.last_cpc = float(outcome.get("cpc", 0.0))
        self.state.last_clicks = int(outcome.get("clicks", 0))
        self.state.last_reward = float(outcome.get("reward", 0.0)) 

    def charge(self, amount: float) -> None:
        self.state.budget = max(0.0, self.state.budget - amount)

    def can_pay(self, expected_cost: float) -> bool:
        return self.state.budget >= expected_cost
