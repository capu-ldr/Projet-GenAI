"""Download ChEBI-20 (if missing), write molecules.jsonl and Morgan fingerprints.

    python scripts/prepare_data.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from molqr.chem import FP_BITS, FP_RADIUS, morgan_fingerprints
from molqr.config import load_config
from molqr.data import CHEBI20_URL, SPLITS, load_chebi20, molecules_to_records, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    raw = Path(cfg["paths"]["raw"])
    raw.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        f = raw / f"{s}.txt"
        if not f.exists():
            print(f"downloading {s} ...")
            urllib.request.urlretrieve(CHEBI20_URL.format(split=s), f)

    mols = load_chebi20(raw)
    records = molecules_to_records(mols)
    out = Path(cfg["paths"]["processed"])
    write_jsonl(records, out / "molecules.jsonl")

    fps = morgan_fingerprints([m.smiles for m in mols])
    np.save(out / "fingerprints.npy", fps)

    n_bad = int((fps.sum(axis=1) == 0).sum())
    stats = {
        "n_molecules": len(mols),
        "per_split": dict(Counter(m.split for m in mols)),
        "unparsable_smiles": n_bad,
        "fingerprint": {"type": "morgan", "radius": FP_RADIUS, "bits": FP_BITS},
        "mean_description_words": float(np.mean([len(m.description.split()) for m in mols])),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
