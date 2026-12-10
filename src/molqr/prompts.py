"""Prompts for query generation (Qwen3-8B) and for the rewriter policy, plus
heuristics that extract ChEBI-style phrases from gold descriptions."""
from __future__ import annotations

import re

LEVELS = ("short", "sentence", "full")

QUERYGEN_SYSTEM = (
    "You write realistic search queries that a chemist or a student would type into a "
    "molecule search engine. Never copy the exact name, IUPAC name or formula of the "
    "molecule. Answer with the query only."
)

QUERYGEN_USER = {
    "short": "Molecule description:\n{description}\n\nWrite a 2 to 4 word search query for this molecule.",
    "sentence": "Molecule description:\n{description}\n\nWrite a one-sentence search query (at most 20 words) "
                "describing what the user is looking for.",
}

REWRITE_SYSTEM = (
    "You expand short chemistry search queries for a text-to-molecule search engine that was "
    "trained on ChEBI descriptions. Output ONLY a comma-separated list of 3 to 8 extra phrases "
    "(chemical classes, functional groups, structural features, biological roles) that describe "
    "the molecule the user is most likely looking for. No explanation, no numbering."
)


def rewrite_messages(query: str, few_shot: list[tuple[str, str]] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": REWRITE_SYSTEM}]
    for q, a in few_shot or []:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": query})
    return msgs


def querygen_messages(description: str, level: str) -> list[dict]:
    return [
        {"role": "system", "content": QUERYGEN_SYSTEM},
        {"role": "user", "content": QUERYGEN_USER[level].format(description=description)},
    ]


def strip_think(text: str) -> str:
    """Qwen3 may emit an (empty) <think></think> block; drop it."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ---------- heuristics on ChEBI descriptions (dev queries, few-shot targets) ----------

_IT_IS = re.compile(r"\bIt is (?:a|an) (.+?)\.(?:\s|$)")
_ROLE = re.compile(r"\bIt has a role as (?:a|an) (.+?)\.(?:\s|$)")
_FIRST = re.compile(r"^The molecule is (?:a|an) (.+?)(?: that | which | in which | obtained | with |, |\.)")


def _split_list(s: str) -> list[str]:
    # split on ", " / " and " but never on commas inside chemical names ("1,3-thiazole")
    parts = re.split(r",\s+(?:and\s+)?(?:an?\s+)?|\s+and\s+(?:an?\s+)?", s)
    return [re.sub(r"^(?:a|an)\s+", "", p.strip()) for p in parts if p.strip()]


_GENERIC = re.compile(r"^(?:conjugate (?:acid|base)|tautomer|enantiomer|stable isotope|member of|metabolite$)", re.IGNORECASE)


def chebi_phrases(description: str, max_phrases: int = 8) -> list[str]:
    """Class and role phrases stated in a ChEBI description ("It is a X, a Y and a Z")."""
    out: list[str] = []
    for rx in (_IT_IS, _ROLE):
        for m in rx.finditer(description):
            out.extend(_split_list(m.group(1)))
    seen, uniq = set(), []
    for p in out:
        if p.lower() not in seen and len(p.split()) <= 6:
            seen.add(p.lower())
            uniq.append(p)
    return uniq[:max_phrases]


def heuristic_query(description: str, level: str) -> str:
    """CPU-only stand-in for Qwen3-8B query generation (dev and unit tests only)."""
    if level == "full":
        return description
    if level == "sentence":
        return re.split(r"(?<=\.)\s", description, maxsplit=1)[0]
    phrases = [p for p in chebi_phrases(description) if not _GENERIC.match(p)]
    if phrases:
        return " ".join(phrases[0].split()[:4])
    m = _FIRST.search(description)
    return " ".join(m.group(1).split()[:4]) if m else " ".join(description.split()[3:6])
