"""Train the rewriter with GRPO (TRL). Mode `sequence` = baseline B4, `perphrase` = ours.

    accelerate launch scripts/train_grpo.py --config configs/grpo_b4.yaml
    accelerate launch scripts/train_grpo.py --config configs/grpo_perphrase.yaml seed=1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from molqr.common import build_scorer, load_queries, set_seed
from molqr.config import load_config
from molqr.grpo import get_perphrase_trainer_class, make_format_reward, make_retrieval_reward
from molqr.prompts import rewrite_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_b4.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg["seed"])

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    t = cfg["train"]
    run_dir = Path(cfg["paths"]["outputs"]) / f"{t['run_name']}_seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    def to_ds(rows):
        return Dataset.from_list([{"prompt": rewrite_messages(r["query"]), "query": r["query"],
                                   "target_idx": r["target_idx"], "level": r["level"]} for r in rows])

    train_ds = to_ds(load_queries(cfg, "train", t["train_levels"]))
    eval_ds = to_ds(load_queries(cfg, "validation", ["short", "sentence"], t["eval_queries"], cfg["seed"]))

    scorer = build_scorer(cfg)
    reward_funcs = [make_retrieval_reward(scorer), make_format_reward()]

    gcfg = GRPOConfig(
        output_dir=str(run_dir),
        run_name=t["run_name"],
        seed=cfg["seed"],
        learning_rate=t["learning_rate"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        num_train_epochs=t["num_train_epochs"],
        max_steps=t["max_steps"],
        num_generations=t["num_generations"],
        max_completion_length=cfg["policy"]["max_completion_length"],
        temperature=t["temperature"],
        beta=t["beta_kl"],
        reward_weights=[1.0, t["format_reward_weight"]],
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=t["use_vllm"],
        vllm_mode=t["vllm_mode"],
        bf16=True,
        logging_steps=t["logging_steps"],
        save_steps=t["save_steps"],
        eval_strategy="steps",
        eval_steps=t["save_steps"],
        log_completions=True,
        report_to=t.get("report_to", "none"),
    )
    lc = cfg["policy"]["lora"]
    peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                             target_modules=lc["target_modules"], task_type="CAUSAL_LM")

    common = {"model": cfg["policy"]["model"], "reward_funcs": reward_funcs, "args": gcfg,
              "train_dataset": train_ds, "eval_dataset": eval_ds, "peft_config": peft_config}
    if t["mode"] == "sequence":
        trainer = GRPOTrainer(**common)
    elif t["mode"] == "perphrase":
        pp = cfg["perphrase"]
        trainer = get_perphrase_trainer_class()(
            **common, scorer=scorer, n_branch_points=pp["n_branch_points"],
            n_alternatives=pp["n_alternatives"], beta_phrase=pp["beta_phrase"],
            alt_max_new_tokens=pp["alt_max_new_tokens"], seed=cfg["seed"])
    else:
        raise ValueError(t["mode"])

    trainer.train()
    trainer.save_model(str(run_dir / "final"))
    print(f"saved LoRA adapter to {run_dir / 'final'}")


if __name__ == "__main__":
    main()
