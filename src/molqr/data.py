"""Loading ChEBI-20 (MolT5 release: CID \\t SMILES \\t description)."""
from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

SPLITS = ("train", "validation", "test")
CHEBI20_URL = "https://raw.githubusercontent.com/blender-nlp/MolT5/main/ChEBI-20_data/{split}.txt"


@dataclass(frozen=True)
class Molecule:
    cid: str
    smiles: str
    description: str
    split: str


def read_split(path: str | Path, split: str) -> list[Molecule]:
    """Read one ChEBI-20 split file. QUOTE_NONE: descriptions contain stray quotes."""
    rows: list[Molecule] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        if header[:3] != ["CID", "SMILES", "description"]:
            raise ValueError(f"Unexpected header in {path}: {header}")
        for r in reader:
            if len(r) < 3:
                continue
            rows.append(Molecule(cid=r[0], smiles=r[1], description=r[2].strip(), split=split))
    return rows


def load_chebi20(raw_dir: str | Path) -> list[Molecule]:
    """All 3 splits, in a fixed order (train, validation, test). Index = global molecule id."""
    raw_dir = Path(raw_dir)
    mols: list[Molecule] = []
    for s in SPLITS:
        mols.extend(read_split(raw_dir / f"{s}.txt", s))
    return mols


def write_jsonl(items: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def molecules_to_records(mols: list[Molecule]) -> list[dict]:
    return [{"idx": i, **asdict(m)} for i, m in enumerate(mols)]
