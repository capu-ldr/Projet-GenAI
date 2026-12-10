"""Chemistry utilities: Morgan fingerprints and Tanimoto similarity (RDKit)."""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

FP_RADIUS = 2
FP_BITS = 2048


def _generator(radius: int = FP_RADIUS, n_bits: int = FP_BITS):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def morgan_fingerprints(smiles: list[str], radius: int = FP_RADIUS, n_bits: int = FP_BITS) -> np.ndarray:
    """Return a packed uint8 matrix (n, n_bits/8). Unparsable SMILES get an all-zero row."""
    gen = _generator(radius, n_bits)
    out = np.zeros((len(smiles), n_bits // 8), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        bits = gen.GetFingerprintAsNumPy(mol).astype(bool)
        out[i] = np.packbits(bits)
    return out


_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.int32)


def tanimoto(fp_a: np.ndarray, fp_b: np.ndarray) -> np.ndarray:
    """Tanimoto between one packed fingerprint `fp_a` (d,) and rows of `fp_b` (k, d) or (d,)."""
    fp_b = np.atleast_2d(fp_b)
    inter = _POPCOUNT[np.bitwise_and(fp_a[None, :], fp_b)].sum(axis=1)
    union = _POPCOUNT[np.bitwise_or(fp_a[None, :], fp_b)].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return sim.astype(np.float32)
