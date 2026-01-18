from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import trange

from .config import SimConfig
from .agents_base import BaseAgent
from .auction_mechanisms import run_auction
from .env_models import EnvModel
from .metrics import MetricsTracker

@dataclass
class SimulationOutput:
    tracker: MetricsTracker

def run_simulation(cfg: SimConfig, agents: List[BaseAgent]) -> SimulationOutput:
    cfg.validate()

    rng = np.random.default_rng(cfg.seed)
    env = EnvModel(base_ctr=cfg.base_ctr, slot_factors=cfg.slot_factors, rng=rng)
    tracker = MetricsTracker()

    n = len(agents)
    if n != cfg.n_agents:
        raise ValueError("Number of agents passed does not match cfg.n_agents")

    for r in trange(cfg.rounds, desc="Simulating"):
        bids = np.zeros(n, dtype=float)
        qualities = np.zeros(n, dtype=float)
        budgets = np.zeros(n, dtype=float)

        context: Dict[str, Any] = {"round": r}

        for i, ag in enumerate(agents):
            qualities[i] = ag.state.quality
            budgets[i] = ag.state.budget
            if ag.state.budget <= 0:
                bids[i] = 0.0
            else:
                bids[i] = float(max(0.0, ag.bid(context)))

        res = run_auction(bids=bids, qualities=qualities, n_slots=cfg.n_slots, mechanism=cfg.mechanism)

        agent_slot: List[Optional[int]] = [None] * n
        agent_cpc: List[float] = [0.0] * n
        for slot_idx, winner in enumerate(res.slot_winners):
            if winner is None:
                continue
            agent_slot[winner] = slot_idx
            agent_cpc[winner] = float(res.slot_cpc[slot_idx])

        for i, ag in enumerate(agents):
            slot = agent_slot[i]
            cpc = agent_cpc[i]

            clicks = 0
            cost = 0.0
            reward = 0.0

            if slot is not None and ag.state.budget > 0:
                p_click = env.click_probability(slot=slot, quality=ag.state.quality)
                clicks = env.sample_clicks(p_click, impressions=1)
                cost = cpc * clicks

                if cost > ag.state.budget:
                    clicks = 0
                    cost = 0.0

                ag.charge(cost)

                reward = (ag.state.value_per_click - cpc) * clicks

            ag.observe({"slot": slot, "cpc": cpc, "clicks": clicks, "reward": reward})

            tracker.log_round({
                "round": r,
                "agent_id": ag.id,
                "bid": float(ag.state.last_bid),
                "quality": float(ag.state.quality),
                "value_per_click": float(ag.state.value_per_click),
                "budget": float(ag.state.budget),
                "slot": slot,
                "cpc": float(cpc),
                "clicks": int(clicks),
                "cost": float(cost),
                "reward": float(reward),
                "mechanism": cfg.mechanism,
            })

    return SimulationOutput(tracker=tracker)
