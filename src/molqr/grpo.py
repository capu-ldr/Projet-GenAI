"""GRPO training glue for TRL (tested against trl==1.20.0).

* make_retrieval_reward(): sequence-level reward function for GRPOTrainer (baseline B4,
  GRAPE-style: one score per rewrite).
* PerPhraseGRPOTrainer: GRPOTrainer whose advantages become (B, T): the usual GRPO
  advantage plus beta * per-phrase credit on the tokens of the branched phrases.
"""
from __future__ import annotations

import numpy as np

from .perphrase import (
    char_span_to_tokens,
    choose_branch_points,
    compose,
    first_phrase,
    normalize_credits,
    phrase_credit,
    split_phrases,
    token_char_ends,
)
from .prompts import strip_think


def completion_text(c) -> str:
    """TRL passes str (standard format) or [{'role': 'assistant', 'content': ...}] (conversational)."""
    if isinstance(c, list):
        c = c[-1]["content"] if c else ""
    return strip_think(c)


def make_retrieval_reward(scorer):
    def retrieval_reward(prompts, completions, query, target_idx, **kwargs):
        texts = [compose(q, completion_text(c)) for q, c in zip(query, completions)]
        return scorer.score(texts, target_idx).rewards.tolist()

    retrieval_reward.__name__ = "retrieval_reward"
    return retrieval_reward


def make_format_reward(min_phrases: int = 2, max_phrases: int = 10):
    """Small shaping term: 1 if the output is a plain list of 2..10 phrases, else 0."""

    def format_reward(completions, **kwargs):
        out = []
        for c in completions:
            n = len(split_phrases(completion_text(c)))
            out.append(1.0 if min_phrases <= n <= max_phrases else 0.0)
        return out

    format_reward.__name__ = "format_reward"
    return format_reward


def _build_trainer_class():
    import torch
    from trl import GRPOTrainer

    class PerPhraseGRPOTrainer(GRPOTrainer):
        def __init__(self, *args, scorer=None, n_branch_points: int = 2, n_alternatives: int = 4,
                     beta_phrase: float = 0.5, alt_max_new_tokens: int = 16, seed: int = 0, **kwargs):
            super().__init__(*args, **kwargs)
            if scorer is None:
                raise ValueError("PerPhraseGRPOTrainer needs a scorer")
            self.scorer = scorer
            self.n_branch_points = n_branch_points
            self.n_alternatives = n_alternatives
            self.beta_phrase = beta_phrase
            self.alt_max_new_tokens = alt_max_new_tokens
            self.rng = np.random.default_rng(seed)

        # ---- sampling M alternative phrases from the current policy, given a prefix ----
        @torch.no_grad()
        def _sample_alternatives(self, prompt_texts: list[str]) -> list[list[str]]:
            tok = self.processing_class
            model = self.accelerator.unwrap_model(self.model)
            was_training = model.training
            model.eval()
            enc = tok(prompt_texts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
            gen = model.generate(**enc, do_sample=True, temperature=self.temperature or 1.0,
                                 max_new_tokens=self.alt_max_new_tokens,
                                 num_return_sequences=self.n_alternatives, pad_token_id=tok.pad_token_id)
            if was_training:
                model.train()
            new = gen[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            return [[first_phrase(t) for t in texts[i * self.n_alternatives:(i + 1) * self.n_alternatives]]
                    for i in range(len(prompt_texts))]

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            if not self.model.training:
                return out
            tok = self.processing_class
            comp_ids = out["completion_ids"]
            comp_mask = out["completion_mask"]
            B, T = comp_ids.shape

            jobs = []  # (row, phrase, prefix_text, chosen_text)
            prompt_texts = []
            for i in range(B):
                ids = comp_ids[i][comp_mask[i].bool()].tolist()
                text = tok.decode(ids, skip_special_tokens=True)
                phrases = split_phrases(text)
                for k in choose_branch_points(len(phrases), self.n_branch_points, self.rng):
                    ph = phrases[k]
                    prefix = text[:ph.start]
                    jobs.append((i, ph, ids, prefix, text[:ph.end]))
                    chat = tok.apply_chat_template(inputs[i]["prompt"], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    prompt_texts.append(chat + prefix)
            if not jobs:
                return out

            alts = self._sample_alternatives(prompt_texts)
            queries, targets, owner = [], [], []
            for j, (i, ph, ids, prefix, chosen) in enumerate(jobs):
                q, t = inputs[i]["query"], inputs[i]["target_idx"]
                queries.append(compose(q, chosen))
                targets.append(t)
                owner.append((j, -1))
                for a in alts[j]:
                    queries.append(compose(q, prefix + a))
                    targets.append(t)
                    owner.append((j, 0))
            rewards = self.scorer.score(queries, targets).rewards

            chosen_r = {}
            alt_r: dict[int, list[float]] = {}
            for (j, kind), r in zip(owner, rewards):
                if kind == -1:
                    chosen_r[j] = r
                else:
                    alt_r.setdefault(j, []).append(r)
            credits = normalize_credits([phrase_credit(chosen_r[j], np.array(alt_r.get(j, [])))
                                         for j in range(len(jobs))])

            adv = out["advantages"].unsqueeze(1).expand(B, T).clone().float()
            char_ends_cache: dict[int, list[int]] = {}
            for j, (i, ph, ids, _, _) in enumerate(jobs):
                if i not in char_ends_cache:
                    char_ends_cache[i] = token_char_ends(tok, ids)
                for t in char_span_to_tokens(char_ends_cache[i], ph.start, ph.end):
                    adv[i, t] += self.beta_phrase * credits[j]
            out["advantages"] = adv
            mode = "train"
            self._metrics[mode]["perphrase/credit_abs_mean"].append(float(np.mean(np.abs(credits))))
            return out

        def _compute_loss(self, model, inputs):
            adv = inputs["advantages"]
            if adv.dim() == 2:  # TRL trims padded completion columns but not our (B, T) advantages
                inputs = dict(inputs)
                inputs["advantages"] = adv[:, : inputs["completion_ids"].size(1)]
            return super()._compute_loss(model, inputs)

    return PerPhraseGRPOTrainer


def get_perphrase_trainer_class():
    return _build_trainer_class()
