"""AdaBoost with decision stumps, implemented from scratch in numpy.

mode="slide": simplified version from the lecture (99MultiplicativeWeights.pdf, slide 24)
mode="full":  full AdaBoost by Freund & Schapire (1997)
Input and output labels are 0/1, as in the slides.
"""
import numpy as np


class Stump:
    """Points with x[feature] <= threshold get label `left`, the rest get the other one (slide 23)."""

    def __init__(self, feature, threshold, left):
        self.feature, self.threshold, self.left = feature, threshold, left

    def predict(self, X):
        return np.where(X[:, self.feature] <= self.threshold, self.left, 1 - self.left)


def train_stump(X, y, w):
    """Try every feature, threshold and direction; return the stump with the lowest weighted error."""
    best_err, best = np.inf, None
    total, ones = w.sum(), w[y == 1].sum()
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        x, wy, wo = X[order, j], (w * (y == 1))[order], (w * (y == 0))[order]
        cut = np.flatnonzero(x[1:] > x[:-1])  # only split between two distinct values
        if len(cut) == 0:
            continue
        # left = 1: errors are the 0-labels on the left and the 1-labels on the right
        err1 = np.cumsum(wo)[cut] + ones - np.cumsum(wy)[cut]
        for left, err in ((1, err1), (0, total - err1)):
            k = int(np.argmin(err))
            if err[k] < best_err - 1e-12:
                best_err = err[k]
                best = Stump(j, (x[cut[k]] + x[cut[k] + 1]) / 2, left)
    return best, best_err / total


class AdaBoost:
    def __init__(self, T=100, mode="full"):
        if mode not in ("slide", "full"):
            raise ValueError("mode must be 'slide' or 'full'")
        self.T, self.mode = T, mode

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        n = len(y)
        w = np.full(n, 1 / n)                      # initialize to 1/n
        self.stumps, self.alphas, self.errors = [], [], []
        for _ in range(self.T):
            stump, err = train_stump(X, y, w)      # train a stump on the weighted data
            if stump is None or err >= 0.5 - 1e-12:
                break                              # no better than random guessing
            wrong = stump.predict(X) != y
            if self.mode == "slide":
                alpha = 1.0                        # one vote per stump
                w = np.where(wrong, 2 * w, w)      # double the weight of misclassified points
            else:
                e = max(err, 1e-10)
                alpha = 0.5 * np.log((1 - e) / e)  # better stumps get heavier votes
                w = w * np.exp(np.where(wrong, alpha, -alpha))
            w /= w.sum()                           # normalize
            self.stumps.append(stump)
            self.alphas.append(alpha)
            self.errors.append(err)
        self.weights = w
        return self

    def staged_predict(self, X):
        """Predictions after 1, 2, ..., T rounds."""
        X = np.asarray(X, float)
        score = np.zeros(len(X))
        for stump, alpha in zip(self.stumps, self.alphas):
            score += alpha * (2 * stump.predict(X) - 1)
            yield (score > 1e-12).astype(int)      # break ties in favor of 0

    def predict(self, X):
        pred = np.zeros(len(X), int)
        for pred in self.staged_predict(X):
            pass
        return pred
