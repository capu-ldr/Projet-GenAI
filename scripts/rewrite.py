"""Produce rewrites for an evaluation split with one system, then score them.

Systems:
  raw          B0: the query as is
  prompted     B1/B2: few-shot prompting of --model (Qwen3-1.7B -> B1, Qwen3-8B -> B2)
  trained      B3/B4/ours: --model base + --lora adapter dir
  dev          CPU stand-in (pipeline debugging only)

    python scripts/rewrite.py --config configs/base.yaml --system raw --name b0
    python scripts/rewrite.py --config configs/base.yaml --system prompted --model Qwen/Qwen3-8B --name b2
    python scripts/rewrite.py --config configs/base.yaml --system trained --lora outputs/perphrase_qwen3-1.7b/final --name ours
"""
from __future__ import annotations

import argparse
from pathlib import Path

from molqr.common import load_molecules, load_queries, set_seed
from molqr.config import load_config
from molqr.data import write_jsonl
from molqr.generation import dev_rewrites, few_shot_examples, vllm_rewrites
from molqr.perphrase import compose


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--system", required=True, choices=["raw", "prompted", "trained", "dev"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)

    rows = load_queries(cfg, args.split, cfg["eval"]["levels"], args.limit, seed)
    queries = [r["query"] for r in rows]
    latency = 0.0
    if args.system == "raw":
        completions = [""] * len(rows)
    elif args.system == "dev":
        mols = load_molecules(cfg)
        descs = [m["description"] for m in mols]
        completions = [g[0] for g in dev_rewrites([descs[r["target_idx"]] for r in rows], descs, 1, seed)]
    else:
        model = args.model or cfg["policy"]["model"]
        few = few_shot_examples(load_molecules(cfg), 4, seed) if args.system == "prompted" else None
        outs, latency = vllm_rewrites(model, queries, n=1, temperature=0.0, lora_path=args.lora,
                                      few_shot=few, max_tokens=cfg["policy"]["max_completion_length"], seed=seed)
        completions = [o[0] for o in outs]

    out = [{**r, "system": args.name, "completion": c, "final_query": compose(r["query"], c),
            "latency_ms": latency} for r, c in zip(rows, completions)]
    path = Path(cfg["paths"]["outputs"]) / "rewrites" / f"{args.name}_{args.split}_seed{seed}.jsonl"
    write_jsonl(out, path)
    print(f"wrote {len(out)} rewrites to {path}")


if __name__ == "__main__":
    main()
