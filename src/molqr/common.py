"""Shared loaders used by the scripts."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .data import read_jsonl
from .retriever import build_retriever
from .rewards import RetrievalScorer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_molecules(cfg: dict) -> list[dict]:
    return read_jsonl(Path(cfg["paths"]["processed"]) / "molecules.jsonl")


def load_fingerprints(cfg: dict) -> np.ndarray:
    return np.load(Path(cfg["paths"]["processed"]) / "fingerprints.npy")


def load_queries(cfg: dict, split: str, levels: list[str] | None = None, limit: int | None = None,
                 seed: int = 0) -> list[dict]:
    rows = read_jsonl(Path(cfg["paths"]["queries"]) / f"queries_{split}.jsonl")
    if levels:
        rows = [r for r in rows if r["level"] in levels]
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


def build_scorer(cfg: dict, molecules: list[dict] | None = None) -> RetrievalScorer:
    molecules = molecules or load_molecules(cfg)
    retriever = build_retriever(cfg["engine"], molecules)
    r = cfg["reward"]
    return RetrievalScorer(retriever, load_fingerprints(cfg), lam=r["lam"], topk=r["topk"],
                           rank_reward=r.get("rank_reward", "log"))
