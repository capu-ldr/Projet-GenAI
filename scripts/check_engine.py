"""Week-1 sanity check of the frozen engine: query = gold description (and the other levels).

Expected for a healthy MoleculeSTM on full descriptions: Hits@1 well above chance
(1/33k); if it is near zero, the checkpoint or the text pooling is wrong -> plan B.

    python scripts/check_engine.py --config configs/base.yaml --split test --limit 1000
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from molqr.common import build_scorer, load_queries
from molqr.config import load_config
from molqr.metrics import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    scorer = build_scorer(cfg)
    report = {}
    for lvl in cfg["eval"]["levels"]:
        rows = load_queries(cfg, args.split, [lvl], args.limit, cfg["seed"])
        res = scorer.score([r["query"] for r in rows], [r["target_idx"] for r in rows])
        report[lvl] = summarize(res.ranks, res.top1_tanimoto)
        report[lvl]["mean_reward"] = float(np.mean(res.rewards))
    print(json.dumps({"engine": cfg["engine"]["type"], "N": scorer.n, **report}, indent=2))


if __name__ == "__main__":
    main()
