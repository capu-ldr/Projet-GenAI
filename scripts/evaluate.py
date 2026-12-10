"""Score rewrite files with the frozen engine: Hits@1, Hits@10, MRR, top-1 Tanimoto,
latency, per query level, with bootstrap CIs. Optional paired comparison to a reference.

    python scripts/evaluate.py --config configs/base.yaml --rewrites outputs/rewrites/ours_test_seed0.jsonl \
        --reference outputs/rewrites/b0_test_seed0.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from molqr.common import build_scorer
from molqr.config import load_config
from molqr.data import read_jsonl
from molqr.metrics import paired_bootstrap_delta, summarize, summarize_with_ci


def score_file(scorer, path: str) -> dict[str, dict]:
    rows = read_jsonl(path)
    res = scorer.score([r["final_query"] for r in rows], [r["target_idx"] for r in rows])
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["level"], []).append(i)
    by["all"] = list(range(len(rows)))
    return {lvl: {"qids": [rows[i]["qid"] for i in idx], "ranks": res.ranks[idx],
                  "tan": res.top1_tanimoto[idx], "latency_ms": rows[0].get("latency_ms", 0.0)}
            for lvl, idx in by.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--rewrites", required=True, nargs="+")
    ap.add_argument("--reference", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    scorer = build_scorer(cfg)
    n_boot = cfg["eval"]["n_boot"]

    ref = score_file(scorer, args.reference) if args.reference else None
    for path in args.rewrites:
        scored = score_file(scorer, path)
        report = {}
        for lvl, d in scored.items():
            rep = summarize(d["ranks"], d["tan"])
            rep["ci95"] = summarize_with_ci(d["ranks"], n_boot=n_boot, seed=cfg["seed"])
            rep["latency_ms_per_query"] = d["latency_ms"]
            if ref and lvl in ref:
                rmap = dict(zip(ref[lvl]["qids"], ref[lvl]["ranks"]))
                pairs = [(rmap[q], r) for q, r in zip(d["qids"], d["ranks"]) if q in rmap]
                if pairs:
                    a, b = np.array(pairs, dtype=float).T
                    rep["delta_mrr_vs_reference"] = list(paired_bootstrap_delta(1 / a, 1 / b, n_boot, cfg["seed"]))
            report[lvl] = rep
        out = Path(cfg["paths"]["outputs"]) / "metrics" / (Path(path).stem + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"engine": cfg["engine"]["type"], "file": path, **report}, indent=2))
        print(f"== {path}")
        for lvl, rep in report.items():
            extra = f"  dMRR={rep['delta_mrr_vs_reference'][0]:+.4f} [{rep['delta_mrr_vs_reference'][1]:+.4f},{rep['delta_mrr_vs_reference'][2]:+.4f}]" if "delta_mrr_vs_reference" in rep else ""
            print(f"  {lvl:9s} n={rep['n']:5d}  H@1={rep['hits@1']:.3f}  H@10={rep['hits@10']:.3f}  "
                  f"MRR={rep['mrr']:.3f}  Tan@1={rep['top1_tanimoto']:.3f}{extra}")


if __name__ == "__main__":
    main()
