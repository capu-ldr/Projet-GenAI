"""Precompute frozen MoleculeSTM (Graph / GIN) embeddings for the 33k ChEBI-20 molecules.

Requires the official package:  git clone https://github.com/chao1224/MoleculeSTM && pip install -e MoleculeSTM
plus torch_geometric, and the checkpoint folder from huggingface.co/chao1224/MoleculeSTM
(demo/demo_checkpoints_Graph: molecule_model.pth, mol2latent_model.pth, text_model.pth, text2latent_model.pth).

    python scripts/encode_molecules_moleculestm.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from molqr.common import load_molecules
from molqr.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    from MoleculeSTM.datasets.utils import mol_to_graph_data_obj_simple
    from MoleculeSTM.models import GNN, GNN_graphpred
    from rdkit import Chem
    from torch_geometric.data import Batch

    ckpt = cfg["engine"]["checkpoint_dir"]
    device = cfg["engine"].get("device", "cuda")
    # Hyper-parameters = defaults of the official retrieval scripts
    node = GNN(num_layer=5, emb_dim=300, JK="last", drop_ratio=0.5, gnn_type="gin")
    model = GNN_graphpred(num_layer=5, emb_dim=300, JK="last", graph_pooling="mean", num_tasks=1,
                          molecule_node_model=node)
    model.load_state_dict(torch.load(os.path.join(ckpt, "molecule_model.pth"), map_location="cpu"))
    mol2latent = nn.Linear(300, 256)
    mol2latent.load_state_dict(torch.load(os.path.join(ckpt, "mol2latent_model.pth"), map_location="cpu"))
    model.to(device).eval()
    mol2latent.to(device).eval()

    mols = load_molecules(cfg)
    embs = np.zeros((len(mols), 256), dtype=np.float32)
    n_fail = 0
    with torch.no_grad():
        for s in range(0, len(mols), args.batch_size):
            graphs, rows = [], []
            for i in range(s, min(s + args.batch_size, len(mols))):
                rd = Chem.MolFromSmiles(mols[i]["smiles"])
                if rd is None:
                    n_fail += 1
                    continue
                graphs.append(mol_to_graph_data_obj_simple(rd))
                rows.append(i)
            if not graphs:
                continue
            batch = Batch.from_data_list(graphs).to(device)
            rep, _ = model(batch)
            embs[rows] = mol2latent(rep).float().cpu().numpy()
    out = Path(cfg["engine"]["molecule_embeddings"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, embs)
    print(f"saved {embs.shape} to {out} ({n_fail} unparsable SMILES -> zero vectors)")


if __name__ == "__main__":
    main()
