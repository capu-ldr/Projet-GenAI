"""Generate synthetic user queries at 3 levels (short, sentence, full) from ChEBI-20.

* train: `n_train_queries` molecules sampled from the train split, one level each
  (short and sentence only; "full" is the gold description and needs no LLM).
* validation / test: every molecule, all levels.

    python scripts/generate_queries.py --config configs/base.yaml          # Qwen3-8B with vLLM (GPU)
    python scripts/generate_queries.py --config configs/dev_cpu.yaml       # heuristic, CPU
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from molqr.common import load_molecules
from molqr.config import load_config
from molqr.data import write_jsonl
from molqr.prompts import heuristic_query, querygen_messages, strip_think


def plan(molecules: list[dict], cfg: dict, seed: int) -> dict[str, list[tuple[dict, str]]]:
    rng = random.Random(seed)
    jobs: dict[str, list[tuple[dict, str]]] = {"train": [], "validation": [], "test": []}
    train = [m for m in molecules if m["split"] == "train"]
    for m in rng.sample(train, min(cfg["querygen"]["n_train_queries"], len(train))):
        jobs["train"].append((m, rng.choice(["short", "sentence"])))
    for split in ("validation", "test"):
        for m in molecules:
            if m["split"] == split:
                for lvl in cfg["querygen"]["levels"]:
                    jobs[split].append((m, lvl))
    return jobs


def run_vllm(jobs: list[tuple[dict, str]], cfg: dict) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(cfg["querygen"]["model"], dtype="bfloat16", max_model_len=4096)
    tok = llm.get_tokenizer()
    todo = [(i, m, lvl) for i, (m, lvl) in enumerate(jobs) if lvl != "full"]
    prompts = [tok.apply_chat_template(querygen_messages(m["description"], lvl), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, m, lvl in todo]
    sp = SamplingParams(temperature=cfg["querygen"]["temperature"], max_tokens=48, seed=cfg["seed"])
    outs = llm.generate(prompts, sp)
    texts = [m["description"] for m, _ in jobs]  # "full" level = gold description
    for (i, _, _), o in zip(todo, outs):
        texts[i] = strip_think(o.outputs[0].text).strip().strip('"').splitlines()[0]
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    molecules = load_molecules(cfg)
    backend = cfg["querygen"].get("backend", "vllm")
    out_dir = Path(cfg["paths"]["queries"])
    for split, jobs in plan(molecules, cfg, cfg["seed"]).items():
        if backend == "heuristic":
            texts = [heuristic_query(m["description"], lvl) for m, lvl in jobs]
        else:
            texts = run_vllm(jobs, cfg)
        rows = [{"qid": f"{split}-{k}", "target_idx": m["idx"], "cid": m["cid"], "level": lvl,
                 "query": t, "generator": backend if backend == "heuristic" else cfg["querygen"]["model"]}
                for k, ((m, lvl), t) in enumerate(zip(jobs, texts))]
        write_jsonl(rows, out_dir / f"queries_{split}.jsonl")
        print(f"{split}: {len(rows)} queries")


if __name__ == "__main__":
    main()
