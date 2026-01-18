from __future__ import annotations
import os
import numpy as np

from .config import SimConfig
from .agents_base import AgentState
from .agents_truthful import TruthfulAgent
from .agents_reactive import ReactiveAgent
from .simulation import run_simulation

def build_agents(cfg: SimConfig) -> list:
    rng = np.random.default_rng(cfg.seed)

    agents = []
    for i in range(cfg.n_agents):
        vpc = float(rng.uniform(cfg.vpc_min, cfg.vpc_max))
        q = float(rng.uniform(cfg.quality_min, cfg.quality_max))
        b = float(rng.uniform(cfg.budget_min, cfg.budget_max))

        st = AgentState(agent_id=i, value_per_click=vpc, quality=q, budget=b)

        if i % 2 == 0:
            agents.append(TruthfulAgent(st))
        else:
            agents.append(
                ReactiveAgent(
                    st,
                    target_slot=cfg.reactive_target_slot,
                    step=cfg.reactive_step,
                    min_bid=cfg.reactive_min_bid,
                    max_bid=cfg.reactive_max_bid,
                )
            )
    return agents

def main() -> None:
    cfg = SimConfig(
        seed=None,
        rounds=300,
        n_agents=6,
        n_slots=3,
        mechanism="gsp",  
    )

    agents = build_agents(cfg)
    out = run_simulation(cfg, agents)

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    out.tracker.save_csv(os.path.join(results_dir, "runs.csv"))
    out.tracker.plot_profit_over_time(os.path.join(results_dir, "profit_cumulative.png"))
    out.tracker.plot_avg_slot(os.path.join(results_dir, "avg_slot.png"))

    print("Done.")
    print("Saved:")
    print(" - results/runs.csv")
    print(" - results/profit_cumulative.png")
    print(" - results/avg_slot.png")

if __name__ == "__main__":
    main()
