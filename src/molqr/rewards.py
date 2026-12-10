"""Reward functions for GRPO query rewriting.

R(rewrite) = (1 - lam) * r_rank + lam * s_top10

* r_rank  = 1 - log(rank) / log(N): 1 at rank 1, 0 at rank N. Unlike GRAPE's linear
  reward (1 - rank/N), it still separates rank 1 from rank 10 on a 33k-molecule index.
* s_top10 = max Tanimoto(target, m) over the top-10 retrieved molecules (1.0 if the
  target itself is in the top-10): partial credit for near-identical molecules.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chem import tanimoto


def log_rank_reward(rank: np.ndarray | int, n: int) -> np.ndarray:
    rank = np.asarray(rank, dtype=np.float64)
    if np.any(rank < 1) or np.any(rank > n):
        raise ValueError("ranks must be in [1, N]")
    return 1.0 - np.log(rank) / np.log(n)


def linear_rank_reward(rank: np.ndarray | int, n: int) -> np.ndarray:
    """GRAPE-style reward, kept for the ablation."""
    rank = np.asarray(rank, dtype=np.float64)
    return 1.0 - (rank - 1) / (n - 1)


def top10_tanimoto(target_fp: np.ndarray, topk_fps: np.ndarray) -> float:
    if len(topk_fps) == 0:
        return 0.0
    return float(tanimoto(target_fp, topk_fps).max())


def combined_reward(rank: int, n: int, s_top10: float, lam: float) -> float:
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    return float((1 - lam) * log_rank_reward(rank, n) + lam * s_top10)


@dataclass
class ScoreResult:
    rewards: np.ndarray  # (B,)
    ranks: np.ndarray  # (B,) 1-based
    top1_tanimoto: np.ndarray  # (B,)
    top1_idx: np.ndarray  # (B,)


class RetrievalScorer:
    """Wraps a frozen retriever + fingerprints and turns queries into rewards."""

    def __init__(self, retriever, fingerprints: np.ndarray, lam: float = 0.2, topk: int = 10,
                 rank_reward: str = "log"):
        self.retriever = retriever
        self.fps = fingerprints
        self.lam = lam
        self.topk = topk
        self.rank_reward = rank_reward
        self.n = retriever.n_molecules

    def score(self, queries: list[str], target_idx: list[int] | np.ndarray) -> ScoreResult:
        target_idx = np.asarray(target_idx, dtype=np.int64)
        ranks, topk = self.retriever.rank_and_topk(queries, target_idx, k=self.topk)
        rewards = np.empty(len(queries))
        top1_tan = np.empty(len(queries))
        for i, (t, r) in enumerate(zip(target_idx, ranks)):
            sims = tanimoto(self.fps[t], self.fps[topk[i]])
            sims[topk[i] == t] = 1.0
            top1_tan[i] = sims[0]
            if self.rank_reward == "log":
                r_rank = log_rank_reward(r, self.n)
            else:
                r_rank = linear_rank_reward(r, self.n)
            rewards[i] = (1 - self.lam) * r_rank + self.lam * float(sims.max())
        return ScoreResult(rewards=rewards, ranks=ranks, top1_tanimoto=top1_tan, top1_idx=topk[:, 0])
