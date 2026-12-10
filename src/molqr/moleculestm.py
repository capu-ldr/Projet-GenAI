"""MoleculeSTM text encoder (frozen), reproduced from the official repo.

Official code: github.com/chao1224/MoleculeSTM, scripts/downstream_01_retrieval_*.py
  text_repr = text2latent(SciBERT(text)["pooler_output"])   # 768 -> 256
Checkpoints (Hugging Face chao1224/MoleculeSTM, e.g. demo/demo_checkpoints_Graph/):
  text_model.pth, text2latent_model.pth, molecule_model.pth, mol2latent_model.pth

Molecule embeddings are precomputed once with scripts/encode_molecules_moleculestm.py,
which needs the official package (it holds the GIN and the graph featurizer).
"""
from __future__ import annotations

import os

import numpy as np

SCIBERT = "allenai/scibert_scivocab_uncased"


class MoleculeSTMTextEncoder:
    def __init__(self, checkpoint_dir: str, device: str = "cuda", max_seq_len: int = 512):
        import torch
        from torch import nn
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_seq_len = max_seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(SCIBERT)
        self.text_model = AutoModel.from_pretrained(SCIBERT)
        self.text_model.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "text_model.pth"), map_location="cpu"))
        self.text2latent = nn.Linear(768, 256)
        self.text2latent.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "text2latent_model.pth"), map_location="cpu"))
        self.text_model.to(device).eval()
        self.text2latent.to(device).eval()
        for p in list(self.text_model.parameters()) + list(self.text2latent.parameters()):
            p.requires_grad_(False)

    def encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            tok = self.tokenizer(texts, truncation=True, max_length=self.max_seq_len,
                                 padding=True, return_tensors="pt").to(self.device)
            out = self.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"].bool())
            z = self.text2latent(out["pooler_output"])
        return z.float().cpu().numpy()
