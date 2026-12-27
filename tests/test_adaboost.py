import sys
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaboost import AdaBoost, Stump, train_stump
from data import load

# The 8 points on slide 25: 4 blue (0), then 4 red (1)
X8 = np.array([[2, 3], [2, 2], [4, 1], [5, 4], [1, 4], [1, 1], [3, 2], [4, 4]], float)
Y8 = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def test_slide_example():
    w = np.ones(8)  # in units of 1/8, not normalized, as on the slide
    s1, e1 = train_stump(X8, Y8, w)
    assert (s1.feature, s1.threshold, s1.left) == (0, 1.5, 1) and np.isclose(e1, 2 / 8)
    w[s1.predict(X8) != Y8] *= 2
    assert w.tolist() == [1, 1, 1, 1, 1, 1, 2, 2]

    s2, e2 = train_stump(X8, Y8, w)
    assert (s2.feature, s2.threshold, s2.left) == (0, 4.5, 1) and np.isclose(e2, 3 / 10)
    w[s2.predict(X8) != Y8] *= 2
    assert sorted(w.tolist()) == [1, 1, 1, 2, 2, 2, 2, 2]

    # Several stumps tie in round 3; the one on the slide (y <= 3.5) is among them
    s3 = Stump(1, 3.5, 0)
    err3 = w[s3.predict(X8) != Y8].sum() / w.sum()
    assert np.isclose(err3, train_stump(X8, Y8, w)[1])
    votes = s1.predict(X8) + s2.predict(X8) + s3.predict(X8)
    assert ((votes >= 2) == Y8).sum() == 7  # a single stump only gets 6/8


def test_doubling_wrong_equals_halving_right():
    """After normalization, the slide update is the same as multiplicative weights."""
    w = np.array([.1, .2, .3, .4]); wrong = np.array([True, False, True, False])
    a, b = np.where(wrong, 2 * w, w), np.where(wrong, w, w / 2)
    assert np.allclose(a / a.sum(), b / b.sum())


def test_full_update_matches_slide_when_eps_is_one_third():
    alpha = .5 * np.log((1 - 1 / 3) / (1 / 3))
    assert np.isclose(np.exp(alpha) / np.exp(-alpha), 2)


def test_first_round_on_banknotes():
    X, y = load()
    assert len(y) == 1348 and y.sum() == 610
    m = AdaBoost(1).fit(X, y)
    s = m.stumps[0]
    assert (s.feature, s.left) == (0, 1) and np.isclose(s.threshold, 0.3202, atol=1e-3)
    assert np.isclose(m.errors[0], 191 / 1348)


class MyStump(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        self.s_, _ = train_stump(X, y, sample_weight)
        return self

    def predict(self, X):
        return self.s_.predict(X)


def test_matches_sklearn_with_same_stump():
    """With the same stump all predictions match, and sklearn alphas are exactly twice ours."""
    X, y = load()
    mine = AdaBoost(50).fit(X, y)
    sk = AdaBoostClassifier(MyStump(), n_estimators=50).fit(X, y)
    assert np.allclose(sk.estimator_weights_, 2 * np.array(mine.alphas))
    assert (sk.predict(X) == mine.predict(X)).all()
