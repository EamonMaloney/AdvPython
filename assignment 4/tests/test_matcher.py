import csv
import os

import pytest

from matcher.name_matcher import (ExactMatchScorer, JaccardScorer,
                                  LevenshteinScorer, TfidfScorer)

DATA = os.path.join(os.path.dirname(__file__), "data", "test_names.tsv")


def load_pairs():
    with open(DATA, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


PAIRS = load_pairs()


def check(scorer_cls, column):
    """Every pair in the file should get the expected score for this scorer."""
    for row in PAIRS:
        scorer = scorer_cls(row["name1"], row["name2"])
        got = scorer.score(row["name1"], row["name2"])
        assert got == pytest.approx(float(row[column])), row


def test_exact_match():
    check(ExactMatchScorer, "exact")


def test_jaccard():
    check(JaccardScorer, "jaccard")
    # two empty names should not divide by zero
    assert JaccardScorer("", "").score("", "") == 1.0


def test_levenshtein():
    check(LevenshteinScorer, "levenshtein")
    assert LevenshteinScorer("", "").score("", "") == 1.0


def test_tfidf_cosine():
    names = {row[k] for row in PAIRS for k in ("name1", "name2")}
    TfidfScorer.fit(names)
    s = TfidfScorer("", "")
    assert s.score("Joe", "Joe") == pytest.approx(1.0)
    assert s.score("Joe", "Mary") == pytest.approx(0.0)
    assert 0 < s.score("Jon", "John") < 1
    for bad in [(1, 6), (0, 2), (3, 2)]:
        with pytest.raises(ValueError):
            TfidfScorer.fit(names, bad)