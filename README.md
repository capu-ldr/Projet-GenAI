# Per-Phrase Rewards for GRPO Query Rewriting in Text-to-Molecule Retrieval

Course project, *Deep Generative Models* (Project 7, "Image Retrieval with GRPO", applied to molecules).

A small LLM (Qwen3-0.6B/1.7B + LoRA) learns, with GRPO, to expand short user queries
("beta-lactam antibiotic") into phrases that a **frozen** text-to-molecule engine
(MoleculeSTM) understands, so that the target molecule ranks higher among the
33k molecules of ChEBI-20.

Contributions (GRPO query rewriting itself is **not** new, see GRAPE, ICML 2026):
1. first RL query rewriting for text-to-molecule retrieval;
2. **per-phrase credit**: at 2 branch points per rewrite, the generated phrase is compared
   with 4 alternatives sampled from the same prefix (no telescoping, unlike marginal gains);
3. **chemistry-aware partial credit**: Tanimoto similarity between the target and the top-10.

## Layout

```
configs/            base.yaml, grpo_b4.yaml (baseline B4), grpo_perphrase.yaml (ours), dev_cpu.yaml
src/molqr/
  data.py           ChEBI-20 loading (MolT5 release)
  chem.py           Morgan fingerprints, Tanimoto (RDKit)
  retriever.py      DenseRetriever (+FAISS), BM25Retriever (CPU dev only), ranks
  moleculestm.py    frozen MoleculeSTM text encoder (SciBERT pooler -> text2latent)
  rewards.py        1 - log(rank)/log(N) + lam * top-10 Tanimoto; RetrievalScorer
  perphrase.py      phrase splitting, branch points, credits, (B, T) token advantages
  grpo.py           TRL reward functions + PerPhraseGRPOTrainer
  metrics.py        Hits@k, MRR, bootstrap / paired-bootstrap CIs
  prompts.py        query-generation and rewriting prompts, ChEBI phrase heuristics
  generation.py     vLLM sampling, few-shot examples, CPU stand-in policy
scripts/            one script per pipeline step (below)
tests/              unit tests for rewards, metrics, per-phrase credit, retrievers, config
```

## Setup

```bash
pip install -e ".[dev]"            # CPU: data, rewards, metrics, BM25 dev engine, tests
pip install -e ".[train,dev]"      # GPU: + torch, transformers, trl==1.20.0, peft, vllm
pytest                             # 29 tests (~5 s; the trainer smoke test is skipped without the train extras)
```

MoleculeSTM engine (GPU, once):
```bash
git clone https://github.com/chao1224/MoleculeSTM && pip install -e MoleculeSTM torch_geometric
huggingface-cli download chao1224/MoleculeSTM --include "demo/demo_checkpoints_Graph/*" --local-dir checkpoints/moleculestm
mv checkpoints/moleculestm/demo/demo_checkpoints_Graph checkpoints/moleculestm/
```

## Pipeline

| Step | Command | Week |
|---|---|---|
| 1. Data + fingerprints | `python scripts/prepare_data.py` | 1 |
| 2. Engine embeddings | `python scripts/encode_molecules_moleculestm.py` | 1 |
| 3. Synthetic queries (Qwen3-8B) | `python scripts/generate_queries.py` | 1 |
| 4. Engine sanity check | `python scripts/check_engine.py --limit 1000` | 1 |
| 5. Per-phrase go/no-go (rho < 0.9) | `python scripts/correlation_test.py --config configs/grpo_perphrase.yaml` | 1 |
| 6. B0 raw, B1/B2 prompted | `python scripts/rewrite.py --system raw --name b0`<br>`python scripts/rewrite.py --system prompted --model Qwen/Qwen3-1.7B --name b1`<br>`python scripts/rewrite.py --system prompted --model Qwen/Qwen3-8B --name b2` | 2 |
| 7. B4 GRPO, one reward per rewrite | `accelerate launch scripts/train_grpo.py --config configs/grpo_b4.yaml seed=0` | 2 |
| 8. B3 best-of-8 SFT | `python scripts/best_of_n_sft.py` | 2-3 |
| 9. Ours | `accelerate launch scripts/train_grpo.py --config configs/grpo_perphrase.yaml seed=0` | 3-4 |
| 10. Rewrites + metrics with CIs | `python scripts/rewrite.py --system trained --lora outputs/<run>/final --name ours --seed 0`<br>`python scripts/evaluate.py --rewrites outputs/rewrites/ours_test_seed0.jsonl --reference outputs/rewrites/b0_test_seed0.jsonl` | 4 |

Every script takes `--config` and dotted overrides, e.g. `seed=2 policy.model=Qwen/Qwen3-0.6B reward.lam=0`.
Run 3 seeds (0, 1, 2) for every trained system.

**Decision point (end of week 2):** if B4 does not beat B1/B2, switch to B3 (best-of-8 SFT) before going further.

### CPU dry run (no GPU, no Hugging Face access)

```bash
python scripts/prepare_data.py   --config configs/dev_cpu.yaml
python scripts/generate_queries.py --config configs/dev_cpu.yaml      # heuristic queries
python scripts/check_engine.py   --config configs/dev_cpu.yaml --limit 500
python scripts/rewrite.py --config configs/dev_cpu.yaml --system raw --name b0 --limit 1500
python scripts/correlation_test.py --config configs/dev_cpu.yaml --dev
```
The dev engine is BM25 over the *gold* descriptions and the dev policy copies gold phrases:
those numbers only prove that the code runs and must never be reported.

## Reward

`R = (1 - lam) * (1 - log(rank) / log(N)) + lam * max_{m in top-10} Tanimoto(target, m)`, with lam = 0.2,
Morgan fingerprints (radius 2, 2048 bits). The log-rank term separates rank 1 from rank 10 by ~0.22,
whereas GRAPE's linear reward separates them by < 0.001 on 33k molecules (see `tests/test_rewards.py`).

## Per-phrase credit

For phrase k of a rewrite with prefix p: `c_k = R(q + p + chosen_k) - mean_j R(q + p + alt_kj)`, j = 1..4.
Credits are normalised to unit std in the batch and added (times `beta_phrase`) to the GRPO
advantage on the tokens of phrase k (`PerPhraseGRPOTrainer`, TRL 1.20 accepts (B, T) advantages).
Marginal gains `R(p + phrase) - R(p)` are not used: they telescope to the sequence reward.

## Notes / known limitations

* ChEBI-20 (MolT5 release) has 33,008 molecules (26,407 / 3,301 / 3,300); retrieval is over all of them.
* MoleculeSTM was pre-trained on PubChem descriptions, which may overlap ChEBI-20: report it.
* `PerPhraseGRPOTrainer` overrides GRPOTrainer internals: `trl` is pinned to 1.20.0. Alternatives
  are sampled with `model.generate` (HF), which is slower than vLLM; measure the overhead.
* About a third of 8-rewrite groups can have zero reward variance (all ranks equal), which gives
  no GRPO signal; that is why `full`-level queries are excluded from training.
