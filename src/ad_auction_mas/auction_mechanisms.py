from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

@dataclass(frozen=True)
class AuctionResult:
    slot_winners: List[Optional[int]]
    slot_cpc: List[float]
    scores: np.ndarray

def run_auction(
    bids: np.ndarray,
    qualities: np.ndarray,
    n_slots: int,
    mechanism: str = "gsp",
) -> AuctionResult:
    bids = np.asarray(bids, dtype=float)
    qualities = np.asarray(qualities, dtype=float)

    scores = bids * qualities
    order = np.argsort(-scores) 

    slot_winners: List[Optional[int]] = []
    slot_cpc: List[float] = []

    for s in range(n_slots):
        if s >= len(order) or scores[order[s]] <= 0:
            slot_winners.append(None)
            slot_cpc.append(0.0)
            continue

        winner = int(order[s])
        slot_winners.append(winner)

        if mechanism == "first_price":
            cpc = float(bids[winner])
        else:
            if s + 1 < len(order) and scores[order[s + 1]] > 0:
                next_score = float(scores[order[s + 1]])
                q = float(qualities[winner])
                cpc = next_score / q if q > 0 else 0.0
            else:
                cpc = 0.0

        cpc = max(0.0, cpc)
        slot_cpc.append(cpc)

    return AuctionResult(slot_winners=slot_winners, slot_cpc=slot_cpc, scores=scores)
