"""Frozen text-to-molecule retrievers.

Every retriever exposes `n_molecules` and `rank_and_topk(queries, target_idx, k)`
returning 1-based ranks of the targets among ALL molecules and the top-k indices.

* DenseRetriever: precomputed molecule embeddings + a text encoder (MoleculeSTM or
  a Text2Mol-style model). Top-k via FAISS inner product on L2-normalised vectors.
* BM25Retriever: lexical retriever over the gold ChEBI descriptions. DEV ONLY: it
  lets the whole pipeline run on a CPU before the real engine is ready. It is not a
  text-to-molecule model and must never appear in reported results.
"""
from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def ranks_from_scores(scores: np.ndarray, target_idx: np.ndarray, k: int):
    """scores (B, N). Rank = 1 + #molecules scored strictly higher than the target."""
    tgt = scores[np.arange(len(target_idx)), target_idx][:, None]
    ranks = 1 + (scores > tgt).sum(axis=1)
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    topk = np.take_along_axis(part, order, axis=1)
    return ranks.astype(np.int64), topk.astype(np.int64)


class DenseRetriever:
    def __init__(self, mol_embeddings: np.ndarray, encode_text: Callable[[list[str]], np.ndarray],
                 batch_size: int = 256):
        self.mol = _normalize(mol_embeddings)
        self.encode_text = encode_text
        self.batch_size = batch_size
        self.n_molecules = len(self.mol)
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.mol.shape[1])
            self.index.add(self.mol)
        except ImportError:  # FAISS optional: brute force is fine at 33k molecules
            self.index = None

    def rank_and_topk(self, queries: list[str], target_idx: np.ndarray, k: int = 10):
        ranks, topks = [], []
        for s in range(0, len(queries), self.batch_size):
            q = _normalize(self.encode_text(queries[s:s + self.batch_size]))
            scores = q @ self.mol.T
            r, t = ranks_from_scores(scores, np.asarray(target_idx[s:s + self.batch_size]), k)
            if self.index is not None:
                _, t = self.index.search(q, k)
            ranks.append(r)
            topks.append(t)
        return np.concatenate(ranks), np.concatenate(topks)


_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    """BM25 over molecule descriptions (sparse, CPU). Dev/debug engine only."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        from scipy import sparse

        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs))
        for i, d in enumerate(docs):
            toks = tokenize(d)
            lengths[i] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                j = self.vocab.setdefault(t, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append(c)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float32)
        df = np.bincount(cols, minlength=len(self.vocab))
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        tf = tf.tocoo()
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.doc_term = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)
        self.n_molecules = n

    def _scores(self, queries: list[str]) -> np.ndarray:
        from scipy import sparse

        rows, cols, vals = [], [], []
        for i, q in enumerate(queries):
            for t in set(tokenize(q)):
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(self.idf[j])
        qm = sparse.csr_matrix((vals, (rows, cols)), shape=(len(queries), len(self.vocab)), dtype=np.float32)
        return np.asarray((qm @ self.doc_term.T).todense())

    def rank_and_topk(self, queries: list[str], target_idx: np.ndarray, k: int = 10, batch_size: int = 64):
        ranks, topks = [], []
        target_idx = np.asarray(target_idx)
        for s in range(0, len(queries), batch_size):
            scores = self._scores(queries[s:s + batch_size])
            # tiny deterministic tie-break so equal scores don't all share rank 1
            scores = scores - 1e-7 * np.arange(scores.shape[1])[None, :]
            r, t = ranks_from_scores(scores, target_idx[s:s + batch_size], k)
            ranks.append(r)
            topks.append(t)
        return np.concatenate(ranks), np.concatenate(topks)


def build_retriever(cfg: dict, molecules: list[dict]):
    """Factory from the `engine` section of a config."""
    kind = cfg["type"]
    if kind == "bm25_dev":
        return BM25Retriever([m["description"] for m in molecules])
    if kind == "moleculestm":
        from .moleculestm import MoleculeSTMTextEncoder

        enc = MoleculeSTMTextEncoder(cfg["checkpoint_dir"], device=cfg.get("device", "cuda"))
        mol_emb = np.load(cfg["molecule_embeddings"])
        return DenseRetriever(mol_emb, enc.encode)
    raise ValueError(f"Unknown engine type: {kind}")
