import numpy as np
import pandas as pd
import pytest

from nb.nb import NaiveBayes

NEG, POS = 0, 1


@pytest.fixture
def model():
    """Train on the Jurafsky & Martin worked example (Appendix B.3)."""
    df = pd.DataFrame({
        "author": [NEG, NEG, NEG, POS, POS],
        "text": [
            "just plain boring",
            "entirely predictable and lacks energy",
            "no surprises and very few laughs",
            "very powerful",
            "the most fun film of the summer",
        ],
    })
    nb = NaiveBayes(alpha=1)
    nb.train(df)
    return nb


def test_nb_class_priors(model):
    # P(-) = 3/5, P(+) = 2/5
    assert np.allclose(model.priors, [3 / 5, 2 / 5])


def test_nb_class_likelihoods(model):
    v = model.vocabulary
    # 20 word types, so one row per class and one column per word type
    assert len(v) == 20
    assert model.likelihoods.shape == (2, 20)

    # (P(w|-), P(w|+)) worked out by hand with add-one smoothing
    expected = {
        "predictable": (2 / 34, 1 / 29),
        "no": (2 / 34, 1 / 29),
        "fun": (1 / 34, 2 / 29),
        "and": (3 / 34, 1 / 29),
        "the": (1 / 34, 3 / 29),
    }
    for word, (neg_p, pos_p) in expected.items():
        assert model.likelihoods[NEG, v[word]] == pytest.approx(neg_p)
        assert model.likelihoods[POS, v[word]] == pytest.approx(pos_p)

def test_nb_class_likelihoods_sum_to_one(model):
    # Within each class, the probabilities over all words must sum to 1
    assert np.allclose(model.likelihoods.sum(axis=1), 1.0)