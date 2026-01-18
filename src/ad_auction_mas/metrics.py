from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, List
import os
import pandas as pd
import matplotlib.pyplot as plt

@dataclass
class MetricsTracker:
    rows: List[Dict[str, Any]] = field(default_factory=list)

    def log_round(self, row: Dict[str, Any]) -> None:
        self.rows.append(dict(row))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save_csv(self, path: str) -> None:
        df = self.to_dataframe()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)

    def plot_profit_over_time(self, path: str) -> None:
        df = self.to_dataframe()
        if df.empty:
            return

        os.makedirs(os.path.dirname(path), exist_ok=True)

        g = df.groupby(["round", "agent_id"])["reward"].sum().reset_index()
        pivot = g.pivot(index="round", columns="agent_id", values="reward").fillna(0.0)
        cum = pivot.cumsum()

        plt.figure()
        cum.plot()
        plt.title("Cumulative Profit (Reward) per Agent")
        plt.xlabel("Round")
        plt.ylabel("Cumulative Profit")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def plot_avg_slot(self, path: str) -> None:
        df = self.to_dataframe()
        if df.empty:
            return

        os.makedirs(os.path.dirname(path), exist_ok=True)
        df2 = df.copy()
        df2["slot_num"] = pd.to_numeric(df2["slot"], errors="coerce")
        avg = df2.groupby("agent_id")["slot_num"].mean()

        plt.figure()
        avg.plot(kind="bar")
        plt.title("Average Slot per Agent")
        plt.xlabel("Agent ID")
        plt.ylabel("Average Slot")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
