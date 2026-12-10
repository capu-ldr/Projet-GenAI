"""Baseline B3: best-of-8 rejection sampling + supervised fine-tuning (LoRA).

1. sample 8 rewrites per train query from the base policy (vLLM)
2. keep the best one if it beats the raw query's reward
3. SFT the policy on (query -> best rewrite)

    python scripts/best_of_n_sft.py --config configs/grpo_b4.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from molqr.common import build_scorer, load_queries, set_seed
from molqr.config import load_config
from molqr.data import write_jsonl
from molqr.generation import vllm_rewrites
from molqr.perphrase import compose
from molqr.prompts import rewrite_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_b4.yaml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg["seed"])
    t = cfg["train"]
    run_dir = Path(cfg["paths"]["outputs"]) / f"b3_bestof{args.n}_sft_seed{cfg['seed']}"

    rows = load_queries(cfg, "train", t["train_levels"])
    scorer = build_scorer(cfg)
    groups, _ = vllm_rewrites(cfg["policy"]["model"], [r["query"] for r in rows], n=args.n,
                              temperature=1.0, max_tokens=cfg["policy"]["max_completion_length"], seed=cfg["seed"])
    raw = scorer.score([r["query"] for r in rows], [r["target_idx"] for r in rows]).rewards
    flat = [compose(r["query"], c) for r, g in zip(rows, groups) for c in g]
    R = scorer.score(flat, [r["target_idx"] for r in rows for _ in range(args.n)]).rewards
    R = R.reshape(len(rows), args.n)
    best = R.argmax(1)
    keep = [{"messages": rewrite_messages(r["query"]) + [{"role": "assistant", "content": g[b]}]}
            for r, g, b, rb, rr in zip(rows, groups, best, R.max(1), raw) if rb > rr]
    write_jsonl(keep, run_dir / "sft_data.jsonl")
    print(f"kept {len(keep)}/{len(rows)} examples (mean best reward {R.max(1).mean():.3f} vs raw {np.mean(raw):.3f})")

    del scorer  # free the engine before loading the policy for training
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    lc = cfg["policy"]["lora"]
    trainer = SFTTrainer(
        model=cfg["policy"]["model"],
        train_dataset=Dataset.from_list(keep),
        args=SFTConfig(output_dir=str(run_dir), seed=cfg["seed"], learning_rate=1e-4, num_train_epochs=1,
                       per_device_train_batch_size=16, bf16=True, assistant_only_loss=True,
                       logging_steps=10, report_to="none"),
        peft_config=LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                               target_modules=lc["target_modules"], task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(run_dir / "final"))


if __name__ == "__main__":
    main()
