import numpy as np
import pytest

from molqr.chem import morgan_fingerprints, tanimoto
from molqr.rewards import RetrievalScorer, combined_reward, linear_rank_reward, log_rank_reward

N = 33008


def test_log_rank_bounds():
    assert log_rank_reward(1, N) == pytest.approx(1.0)
    assert log_rank_reward(N, N) == pytest.approx(0.0)


def test_log_rank_separates_top_of_ranking_better_than_linear():
    # the reason we moved away from GRAPE's linear reward
    log_gap = log_rank_reward(1, N) - log_rank_reward(10, N)
    lin_gap = linear_rank_reward(1, N) - linear_rank_reward(10, N)
    assert log_gap > 0.2
    assert lin_gap < 0.001


def test_log_rank_monotone():
    r = log_rank_reward(np.arange(1, 1000), N)
    assert np.all(np.diff(r) < 0)


def test_log_rank_rejects_invalid():
    with pytest.raises(ValueError):
        log_rank_reward(0, N)


def test_combined_reward_in_unit_interval():
    for rank in (1, 50, N):
        for s in (0.0, 0.5, 1.0):
            assert 0.0 <= combined_reward(rank, N, s, 0.2) <= 1.0
    assert combined_reward(1, N, 1.0, 0.2) == pytest.approx(1.0)


def test_tanimoto_identity_and_range():
    fps = morgan_fingerprints(["CCO", "CCO", "c1ccccc1", "CCN"])
    sims = tanimoto(fps[0], fps)
    assert sims[0] == pytest.approx(1.0) and sims[1] == pytest.approx(1.0)
    assert sims[2] < 0.2
    assert np.all((sims >= 0) & (sims <= 1))


def test_tanimoto_matches_rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    smi = ["CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O"]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = DataStructs.TanimotoSimilarity(*[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi])
    fps = morgan_fingerprints(smi)
    assert tanimoto(fps[0], fps[1])[0] == pytest.approx(ref, abs=1e-6)


def test_invalid_smiles_gives_zero_fingerprint():
    fps = morgan_fingerprints(["not_a_smiles"])
    assert fps.sum() == 0


class FakeRetriever:
    n_molecules = 4

    def rank_and_topk(self, queries, target_idx, k=10):
        ranks = np.array([1 if "good" in q else 4 for q in queries])
        topk = np.array([[t, 3, 2, 1][:k] if "good" in q else [3, 2, 1, 0][:k] for q, t in zip(queries, target_idx)])
        return ranks, topk


def test_scorer_rewards_target_at_rank_1():
    fps = morgan_fingerprints(["CCO", "CCCO", "c1ccccc1", "CCCCCCCC"])
    sc = RetrievalScorer(FakeRetriever(), fps, lam=0.2, topk=3)
    res = sc.score(["good query", "bad query"], [0, 0])
    assert res.rewards[0] == pytest.approx(1.0)
    assert res.rewards[0] > res.rewards[1]
    assert res.top1_tanimoto[0] == pytest.approx(1.0)
