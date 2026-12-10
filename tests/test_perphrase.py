import numpy as np
import pytest

from molqr.perphrase import (
    char_span_to_tokens,
    choose_branch_points,
    compose,
    first_phrase,
    normalize_credits,
    phrase_credit,
    split_phrases,
    token_advantages,
    token_char_ends,
)


def test_split_phrases_keeps_chemical_commas():
    ph = split_phrases("beta-lactam ring, 1,3-thiazole; carboxylic acid,")
    assert [p.text for p in ph] == ["beta-lactam ring", "1,3-thiazole", "carboxylic acid"]


def test_split_phrases_offsets_point_to_text():
    s = "  fused thiazolidine ,  antibacterial agent"
    for p in split_phrases(s):
        assert s[p.start:p.end] == p.text


def test_compose():
    assert compose("beta-lactam antibiotic", "beta-lactam ring, ") == "beta-lactam antibiotic, beta-lactam ring"
    assert compose("q", "") == "q"


def test_first_phrase():
    assert first_phrase(" cephalosporin, extra stuff") == "cephalosporin"


def test_credit_is_relative_to_same_position_alternatives():
    assert phrase_credit(0.8, np.array([0.6, 0.6, 0.6, 0.6])) == pytest.approx(0.2)
    assert phrase_credit(0.5, np.array([])) == 0.0


def test_branch_points_unique_sorted():
    rng = np.random.default_rng(0)
    pts = choose_branch_points(5, 2, rng)
    assert len(pts) == 2 and pts == sorted(set(pts))
    assert choose_branch_points(1, 2, rng) == [0]
    assert choose_branch_points(0, 2, rng) == []


def test_telescoping_motivation():
    """Marginal gains sum to R(full) - R(query): they add no information over the sequence reward."""
    r = np.array([0.2, 0.35, 0.5, 0.45])  # R(query), R(+p1), R(+p1+p2), R(full)
    gains = np.diff(r)
    assert gains.sum() == pytest.approx(r[-1] - r[0])


class CharTok:
    """1 token = 1 char, enough to test the span mapping."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_char_span_to_tokens_roundtrip():
    text = "ring, thiazolidine, acid"
    ids = [ord(c) for c in text]
    ends = token_char_ends(CharTok(), ids)
    ph = split_phrases(text)[1]
    toks = char_span_to_tokens(ends, ph.start, ph.end)
    assert "".join(text[t] for t in toks) == "thiazolidine"


def test_token_advantages_only_touch_phrase_tokens():
    adv = token_advantages(seq_adv=0.5, seq_len=6, phrase_tokens=[[1, 2]], credits=[1.0], beta=0.5)
    assert adv.tolist() == [0.5, 1.0, 1.0, 0.5, 0.5, 0.5]


def test_normalize_credits_unit_std():
    c = normalize_credits([0.1, -0.1, 0.3, -0.3])
    assert np.std(c) == pytest.approx(1.0, rel=1e-3)
