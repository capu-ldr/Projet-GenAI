"""Per-phrase credit assignment (our main contribution).

A rewrite is a comma-separated list of phrases appended to the user query:
    "beta-lactam antibiotic, beta-lactam ring, fused thiazolidine, carboxylic acid"

At B branch points k of each rewrite we take the prefix that ends just before
phrase k, sample M alternative phrases from the policy given that prefix, and score
every truncated query  q + prefix + phrase  with the frozen retriever. The credit of
the phrase actually generated is

    c_k = R(prefix + chosen_k) - mean_j R(prefix + alt_kj)

i.e. a local, same-position baseline. We deliberately do NOT use the marginal gain
R(prefix_{k+1}) - R(prefix_k): summed over phrases it telescopes to R(full) - R(query),
and for the first phrase it equals GRAPE's single sequence reward.

The credit is added (times beta) to the sequence-level GRPO advantage on the tokens
of phrase k only, giving a (B, T) advantage tensor.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# a comma only separates phrases when followed by a space/end ("1,3-thiazole" stays whole)
SEP = re.compile(r",(?=\s|$)|;|\n")


@dataclass(frozen=True)
class Phrase:
    start: int  # char offset in the completion (inclusive)
    end: int  # char offset (exclusive), separator not included
    text: str


def split_phrases(completion: str) -> list[Phrase]:
    phrases, start = [], 0
    for m in list(SEP.finditer(completion)) + [None]:
        end = m.start() if m else len(completion)
        raw = completion[start:end]
        if raw.strip():
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw.rstrip())
            phrases.append(Phrase(start + lead, start + trail, raw.strip()))
        if m:
            start = m.end()
    return phrases


def compose(query: str, completion: str) -> str:
    """Final query sent to the retriever: the user query followed by the expansion."""
    completion = completion.strip().strip(",;").strip()
    return f"{query}, {completion}" if completion else query


def choose_branch_points(n_phrases: int, n_points: int, rng: np.random.Generator) -> list[int]:
    if n_phrases == 0:
        return []
    return sorted(rng.choice(n_phrases, size=min(n_points, n_phrases), replace=False).tolist())


def phrase_credit(score_chosen: float, scores_alts: np.ndarray) -> float:
    scores_alts = np.asarray(scores_alts, dtype=np.float64)
    if scores_alts.size == 0:
        return 0.0
    return float(score_chosen - scores_alts.mean())


def first_phrase(text: str) -> str:
    """Keep only the first phrase of a sampled continuation (alternatives are 1 phrase)."""
    parts = SEP.split(text.strip(), maxsplit=1)
    return parts[0].strip() if parts else ""


def token_char_ends(tokenizer, token_ids: list[int]) -> list[int]:
    """Char length of decode(token_ids[:i+1]) for each i (robust to BPE merges)."""
    ends, prev = [], 0
    for i in range(len(token_ids)):
        n = len(tokenizer.decode(token_ids[: i + 1], skip_special_tokens=True))
        prev = max(prev, n)
        ends.append(prev)
    return ends


def char_span_to_tokens(char_ends: list[int], start: int, end: int) -> list[int]:
    """Indices of tokens overlapping the char span [start, end)."""
    out, prev_end = [], 0
    for i, e in enumerate(char_ends):
        if e > start and prev_end < end:
            out.append(i)
        prev_end = e
    return out


def token_advantages(seq_adv: np.ndarray, seq_len: int, phrase_tokens: list[list[int]],
                     credits: list[float], beta: float) -> np.ndarray:
    """(T,) advantages: GRPO sequence advantage everywhere + beta*credit on each phrase's tokens."""
    adv = np.full(seq_len, float(seq_adv), dtype=np.float32)
    for toks, c in zip(phrase_tokens, credits):
        for t in toks:
            if t < seq_len:
                adv[t] += beta * c
    return adv


def normalize_credits(credits: list[float], eps: float = 1e-4) -> list[float]:
    """Scale credits to unit std within a batch so beta is comparable to the GRPO advantage."""
    if len(credits) < 2:
        return list(credits)
    c = np.asarray(credits, dtype=np.float64)
    return (c / (c.std() + eps)).tolist()
