"""Sampling rewrites from a policy (vLLM on GPU) or from a CPU stand-in for debugging."""
from __future__ import annotations

import random
import time

from .prompts import chebi_phrases, heuristic_query, rewrite_messages, strip_think


def few_shot_examples(molecules: list[dict], k: int = 4, seed: int = 0) -> list[tuple[str, str]]:
    """k (short query -> real ChEBI phrases) pairs from the TRAIN split, for B1/B2 prompting."""
    rng = random.Random(seed)
    pool = [m for m in molecules if m["split"] == "train" and len(chebi_phrases(m["description"])) >= 4]
    out = []
    for m in rng.sample(pool, k):
        phrases = chebi_phrases(m["description"])
        out.append((heuristic_query(m["description"], "short"), ", ".join(phrases[1:])))
    return out


def vllm_rewrites(model: str, queries: list[str], n: int = 1, temperature: float = 0.0,
                  max_tokens: int = 64, lora_path: str | None = None,
                  few_shot: list[tuple[str, str]] | None = None, seed: int = 0):
    """Returns (list of n completions per query, mean latency in ms per query)."""
    from vllm import LLM, SamplingParams

    kwargs = {"enable_lora": True, "max_lora_rank": 64} if lora_path else {}
    llm = LLM(model, dtype="bfloat16", max_model_len=4096, seed=seed, **kwargs)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(rewrite_messages(q, few_shot), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for q in queries]
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    lora = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("policy", 1, lora_path)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, lora_request=lora)
    latency_ms = 1000 * (time.perf_counter() - t0) / max(len(queries), 1)
    return [[strip_think(o.text) for o in out.outputs] for out in outs], latency_ms


def dev_rewrites(target_descriptions: list[str], all_descriptions: list[str], n: int,
                 seed: int = 0) -> list[list[str]]:
    """CPU stand-in for a policy: each rewrite mixes true ChEBI phrases of the target with
    distractor phrases from random molecules. Only used to exercise the pipeline."""
    rng = random.Random(seed)
    out = []
    for d in target_descriptions:
        gold = chebi_phrases(d)[1:] or ["organic compound"]
        group = []
        for _ in range(n):
            n_gold = rng.randint(0, min(3, len(gold)))
            picks = rng.sample(gold, n_gold)
            for _ in range(rng.randint(1, 3)):
                other = chebi_phrases(rng.choice(all_descriptions))
                if other:
                    picks.append(rng.choice(other))
            rng.shuffle(picks)
            group.append(", ".join(picks))
        out.append(group)
    return out
