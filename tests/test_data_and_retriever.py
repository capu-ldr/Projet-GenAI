import numpy as np

from molqr.config import load_config
from molqr.prompts import chebi_phrases, heuristic_query
from molqr.retriever import BM25Retriever, DenseRetriever, ranks_from_scores

DESC = ("The molecule is a cephalosporin with a beta-lactam ring. It is a cephalosporin, "
        "a member of 1,3-thiazoles and a carboxylic acid. It has a role as an antibacterial drug.")


def test_ranks_from_scores():
    scores = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.1]])
    ranks, topk = ranks_from_scores(scores, np.array([2, 0]), k=2)
    assert ranks.tolist() == [2, 1]
    assert topk[0].tolist() == [1, 2]


def test_dense_retriever_finds_matching_vector():
    mol = np.eye(4, dtype=np.float32)
    enc = lambda texts: np.stack([mol[int(t)] for t in texts])
    r = DenseRetriever(mol, enc)
    ranks, topk = r.rank_and_topk(["2", "3"], np.array([2, 0]), k=2)
    assert ranks[0] == 1 and topk[0, 0] == 2
    assert ranks[1] > 1


def test_bm25_prefers_matching_doc():
    docs = ["a steroid ester", "a beta-lactam antibiotic with a thiazolidine ring", "an amino acid"]
    r = BM25Retriever(docs)
    ranks, _ = r.rank_and_topk(["beta-lactam thiazolidine"], np.array([1]), k=2)
    assert ranks[0] == 1


def test_chebi_phrases_and_heuristic_query():
    ph = chebi_phrases(DESC)
    assert "member of 1,3-thiazoles" in ph and "carboxylic acid" in ph and "antibacterial drug" in ph
    assert heuristic_query(DESC, "short") == "cephalosporin"
    assert heuristic_query(DESC, "full") == DESC


def test_config_extends_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {c: 2, d: 3}\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nb: {c: 5}\n")
    cfg = load_config(tmp_path / "child.yaml", ["b.d=7", "e=x"])
    assert cfg == {"a": 1, "b": {"c": 5, "d": 7}, "e": "x"}
