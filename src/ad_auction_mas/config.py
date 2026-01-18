from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass(frozen=True)
class SimConfig:
    seed: Optional[int] = None

    rounds: int = 200

    n_agents: int = 6
    n_slots: int = 3

    slot_factors: Tuple[float, ...] = (1.0, 0.7, 0.5)

    mechanism: str = "gsp"

    quality_min: float = 0.6
    quality_max: float = 1.0

    vpc_min: float = 0.5
    vpc_max: float = 3.0

    budget_min: float = 20.0
    budget_max: float = 60.0
    base_ctr: float = 0.12

    reactive_target_slot: int = 1  
    reactive_step: float = 0.15    
    reactive_min_bid: float = 0.01
    reactive_max_bid: float = 10.0

    def validate(self) -> None:
        if self.n_slots > len(self.slot_factors):
            raise ValueError("n_slots cannot exceed length of slot_factors.")
        if self.mechanism not in {"gsp", "first_price"}:
            raise ValueError("mechanism must be 'gsp' or 'first_price'.")
