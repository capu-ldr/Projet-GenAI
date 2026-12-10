"""Week-1 go/no-go for the per-phrase reward.

On 500 train queries: sample 8 rewrites per query from the (untrained) policy, compute
  * A    : GRPO sequence advantage of each rewrite (group-normalised reward)
  * c_k  : per-phrase credit at 2 branch points (chosen phrase vs 4 alternatives)
  * g_k  : naive marginal gain R(prefix+phrase) - R(prefix) (the telescoping variant)
and report Spearman correlations. If |rho(c, A)| >= threshold (0.9), per-phrase credit
carries no information beyond the sequence reward -> drop it and keep B4.
Sanity check: rho(g_1, R(first phrase)) should be ~1 (the telescoping issue).

    python scripts/correlation_test.py --config configs/grpo_perphrase.yaml          # GPU, vLLM
    python scripts/correlation_test.py --config configs/dev_cpu.yaml --dev           # CPU stand-in
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from molqr.common import build_scorer, load_molecules, load_queries, set_seed
from molqr.config import load_config
from molqr.generation import dev_rewrites, vllm_rewrites
from molqr.perphrase import choose_branch_points, compose, first_phrase, split_phrases
from molqr.prompts import chebi_phrases, rewrite_messages


def vllm_alternatives(model: str, queries: list[str], prefixes: list[str], m: int, seed: int):
    from vllm import LLM, SamplingParams

    llm = LLM(model, dtype="bfloat16", max_model_len=4096, seed=seed)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(rewrite_messages(q), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + p for q, p in zip(queries, prefixes)]
    outs = llm.generate(prompts, SamplingParams(n=m, temperature=1.0, max_tokens=16, seed=seed))
    return [[first_phrase(o.text) for o in out.outputs] for out in outs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_perphrase.yaml")
    ap.add_argument("--n_queries", type=int, default=500)
    ap.add_argument("--n_generations", type=int, default=8)
    ap.add_argument("--dev", action="store_true", help="CPU stand-in policy (pipeline check only)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg["seed"])
    pp = cfg["perphrase"]
    rng = np.random.default_rng(cfg["seed"])
    prng = random.Random(cfg["seed"])

    mols = load_molecules(cfg)
    descs = [m["description"] for m in mols]
    rows = load_queries(cfg, "train", None, args.n_queries, cfg["seed"])
    scorer = build_scorer(cfg, mols)
    G = args.n_generations

    queries = [r["query"] for r in rows]
    if args.dev:
        groups = dev_rewrites([descs[r["target_idx"]] for r in rows], descs, G, cfg["seed"])
    else:
        groups, _ = vllm_rewrites(cfg["policy"]["model"], queries, n=G, temperature=1.0,
                                  max_tokens=cfg["policy"]["max_completion_length"], seed=cfg["seed"])

    # 1) sequence rewards and GRPO advantages
    flat_q = [compose(q, c) for q, g in zip(queries, groups) for c in g]
    flat_t = [r["target_idx"] for r in rows for _ in range(G)]
    R = scorer.score(flat_q, flat_t).rewards.reshape(len(rows), G)
    A = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)

    # 2) branch points
    jobs = []  # (row, gen, k, prefix, chosen)
    for i, g in enumerate(groups):
        for j, c in enumerate(g):
            ph = split_phrases(c)
            for k in choose_branch_points(len(ph), pp["n_branch_points"], rng):
                jobs.append((i, j, k, c[:ph[k].start], c[:ph[k].end]))
    M = pp["n_alternatives"]
    if args.dev:
        alts = []
        for i, *_ in jobs:
            cands = (chebi_phrases(descs[rows[i]["target_idx"]])[1:] or ["organic compound"]) + \
                    [p for _ in range(3) for p in chebi_phrases(prng.choice(descs))[:1]]
            alts.append([prng.choice(cands) for _ in range(M)])
    else:
        alts = vllm_alternatives(cfg["policy"]["model"], [queries[i] for i, *_ in jobs],
                                 [p for _, _, _, p, _ in jobs], M, cfg["seed"])

    # 3) score chosen / prefix-only / alternatives in one batch
    qs, ts = [], []
    for (i, _, _, prefix, chosen), al in zip(jobs, alts):
        q, t = queries[i], rows[i]["target_idx"]
        qs += [compose(q, chosen), compose(q, prefix)] + [compose(q, prefix + a) for a in al]
        ts += [t] * (2 + M)
    S = scorer.score(qs, ts).rewards.reshape(len(jobs), 2 + M)
    credit = S[:, 0] - S[:, 2:].mean(1)
    gain = S[:, 0] - S[:, 1]
    seq_adv = np.array([A[i, j] for i, j, *_ in jobs])
    first = np.array([k == 0 for _, _, k, _, _ in jobs])

    rho_c, _ = spearmanr(credit, seq_adv)
    rho_g, _ = spearmanr(gain, seq_adv)
    rho_first, _ = spearmanr(gain[first], S[first, 0]) if first.sum() > 2 else (float("nan"), None)
    thr = pp["correlation_threshold"]
    report = {
        "engine": cfg["engine"]["type"], "policy": "dev_stand_in" if args.dev else cfg["policy"]["model"],
        "n_queries": len(rows), "n_branch_points": len(jobs),
        "frac_groups_zero_std": float((R.std(1) < 1e-6).mean()),
        "spearman(per_phrase_credit, seq_advantage)": float(rho_c),
        "spearman(marginal_gain, seq_advantage)": float(rho_g),
        "spearman(marginal_gain_first_phrase, R(first_phrase))": float(rho_first),
        "credit_std": float(credit.std()),
        "threshold": thr,
        "decision": "keep per-phrase reward" if abs(rho_c) < thr else "per-phrase is redundant: fall back to B4",
    }
    out = Path(cfg["paths"]["outputs"]) / "correlation_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
