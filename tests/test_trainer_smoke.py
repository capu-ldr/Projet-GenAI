"""Smoke test: PerPhraseGRPOTrainer runs end-to-end on CPU (tiny random Qwen2, char tokenizer, BM25).
Skipped when the training extras (torch, trl, datasets) are not installed."""
import string

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")


@pytest.mark.slow
def test_perphrase_trainer_smoke(tmp_path):
    from datasets import Dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig

    from molqr.chem import morgan_fingerprints
    from molqr.grpo import get_perphrase_trainer_class, make_format_reward, make_retrieval_reward
    from molqr.retriever import BM25Retriever
    from molqr.rewards import RetrievalScorer

    torch.manual_seed(0)
    chars = list(string.ascii_lowercase + string.digits + " ,-<>/|_:\n")
    vocab = {"<pad>": 0, "<eos>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tk.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = "{% for m in messages %}<|{{ m['role'][:1] }}|>{{ m['content'] | lower }}\n{% endfor %}{% if add_generation_prompt %}<|a|>{% endif %}"
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1, bos_token_id=1))
    # bias the random model toward producing commas/spaces so completions contain several phrases
    with torch.no_grad():
        model.lm_head.weight[vocab[","]] += 0.5; model.lm_head.weight[vocab[" "]] += 0.5

    docs = ["a b c d e f", "g h i j k l", "m n o p q r", "s t u v w x"]
    smiles = ["CC1(C)SC2N(C1C(=O)O)C(=O)C2", "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2=O", "NCC(=O)O", "CCCCCCCCCCCCCCCC(=O)O"]
    scorer = RetrievalScorer(BM25Retriever(docs), morgan_fingerprints(smiles), lam=0.2, topk=3)

    # no system prompt: keeps the tiny model's prompt short
    rows = [{"prompt": [{"role": "user", "content": q}], "query": q, "target_idx": t}
            for q, t in [("zz", 0), ("zz", 1), ("zz", 2), ("zz", 3)] * 2]
    Trainer = get_perphrase_trainer_class()
    args = GRPOConfig(output_dir=str(tmp_path), per_device_train_batch_size=4, num_generations=4, max_steps=2,
                      max_completion_length=24, learning_rate=1e-3, logging_steps=1, report_to="none", use_cpu=True,
                      temperature=1.0, beta=0.0, save_strategy="no", bf16=False)
    tr = Trainer(model=model, processing_class=tok, reward_funcs=[make_retrieval_reward(scorer), make_format_reward()],
                 args=args, train_dataset=Dataset.from_list(rows), scorer=scorer, n_branch_points=2,
                 n_alternatives=3, beta_phrase=0.5, alt_max_new_tokens=6)

    orig = tr._generate_and_score_completions
    seen = {}
    def wrapped(inputs):
        out = orig(inputs)
        seen["adv_shape"] = tuple(out["advantages"].shape); seen["comp_shape"] = tuple(out["completion_ids"].shape)
        a = out["advantages"]; seen["varies_within_row"] = bool((a.max(1).values - a.min(1).values > 1e-6).any()) if a.dim()==2 else False
        return out
    tr._generate_and_score_completions = wrapped
    before = [p.detach().clone() for p in model.parameters()]
    tr.train()
    changed = any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert seen["adv_shape"] == seen["comp_shape"]
    assert seen["varies_within_row"], "per-phrase credit never changed token advantages"
    assert changed
