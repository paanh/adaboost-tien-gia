"""Run all experiments: python src/experiments.py  (outputs go to results/)

Every model is scored with stratified 10-fold cross-validation, repeated 5 times.
In each repeat, every note is tested exactly once.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from adaboost import AdaBoost
from data import FEATURES, load

OUT = Path(__file__).resolve().parents[1] / "results"
REPEATS, FOLDS = 5, 10
T, T_MAX = 100, 200          # T was fixed in advance, not tuned on the test folds
NOISE = (0.0, 0.1, 0.2)
COLORS = {"slide": "#d9652b", "full": "#1f6fb4"}
LABELS = {"slide": "AdaBoost (slide)", "full": "AdaBoost (full)"}


def models(seed):
    return {
        "One stump": AdaBoost(1),
        "AdaBoost (slide)": AdaBoost(T, "slide"),
        "AdaBoost (full)": AdaBoost(T, "full"),
        "AdaBoost (sklearn)": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                                                 n_estimators=T, random_state=seed),
        "Random forest": RandomForestClassifier(300, random_state=seed),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    }


def folds(X, y, seed):
    return StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y)


def count(y, pred):
    """Errors in one repeat, split into the two kinds of mistake."""
    missed = int(np.sum((pred == 0) & (y == 1)))
    false_alarm = int(np.sum((pred == 1) & (y == 0)))
    return {"errors": missed + false_alarm, "missed": missed, "false_alarm": false_alarm}


def flip_labels(y, rate, rng):
    y = y.copy()
    index = rng.permutation(len(y))[:int(rate * len(y))]
    y[index] = 1 - y[index]
    return y


def compare_models(X, y):
    rows = []
    for seed in range(REPEATS):
        for name in models(seed):
            pred = np.zeros(len(y), int)
            for train, test in folds(X, y, seed):
                pred[test] = models(seed)[name].fit(X[train], y[train]).predict(X[test])
            rows.append({"model": name, "repeat": seed, **count(y, pred)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_comparison_runs.csv", index=False)
    table = df.groupby("model", sort=False)[["errors", "missed", "false_alarm"]].mean()
    table["errors_min"] = df.groupby("model").errors.min()
    table["errors_max"] = df.groupby("model").errors.max()
    table["accuracy_%"] = 100 * (1 - table.errors / len(y))
    table["forged_found_%"] = 100 * (1 - table.missed / y.sum())
    table["real_flagged_%"] = 100 * table.false_alarm / (y == 0).sum()
    table = table.round(2)
    table.to_csv(OUT / "model_comparison.csv")
    return table


def label_noise(X, y):
    rows = []
    for seed in range(REPEATS):
        for rate in NOISE:
            for mode in ("slide", "full"):
                rng = np.random.default_rng(seed)
                pred = np.zeros(len(y), int)
                for train, test in folds(X, y, seed):
                    noisy = flip_labels(y[train], rate, rng)  # test labels stay clean
                    pred[test] = AdaBoost(T, mode).fit(X[train], noisy).predict(X[test])
                rows.append({"mode": mode, "noise": rate, "repeat": seed, **count(y, pred)})
    df = pd.DataFrame(rows)
    table = df.groupby(["noise", "mode"], sort=False).errors.agg(["mean", "std", "min", "max"]).round(2)
    table.to_csv(OUT / "label_noise.csv")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for mode in ("slide", "full"):
        d = table.xs(mode, level="mode")
        ax.errorbar(d.index * 100, d["mean"], d["std"], marker="o", capsize=4,
                    color=COLORS[mode], label=LABELS[mode])
    ax.set(xlabel="Flipped training labels (%)", ylabel=f"Errors in {len(y)} notes", xticks=[0, 10, 20])
    ax.set_ylim(0)
    ax.legend(frameon=False)
    save(fig, "label_noise.png")
    return table


def label_swap(X, y):
    """UCI does not say which class is forged, so check that swapping 0 and 1 changes little."""
    rows = []
    for seed in range(REPEATS):
        for mode in ("slide", "full"):
            for name, labels in (("as used", y), ("swapped", 1 - y)):
                pred = np.zeros(len(y), int)
                for train, test in folds(X, y, seed):
                    pred[test] = AdaBoost(T, mode).fit(X[train], labels[train]).predict(X[test])
                rows.append({"mode": mode, "labels": name, "errors": int(np.sum(pred != labels))})
    table = pd.DataFrame(rows).groupby(["mode", "labels"], sort=False).errors.agg(["mean", "min", "max"])
    table.to_csv(OUT / "label_swap.csv")
    return table


def rounds_and_features(X, y):
    train_err = {m: np.zeros(T_MAX) for m in ("slide", "full")}
    test_err = {m: np.zeros(T_MAX) for m in ("slide", "full")}
    share = np.zeros(len(FEATURES))
    for seed in range(REPEATS):
        for train, test in folds(X, y, seed):
            for mode in ("slide", "full"):
                model = AdaBoost(T_MAX, mode).fit(X[train], y[train])
                for t, (a, b) in enumerate(zip(model.staged_predict(X[train]), model.staged_predict(X[test]))):
                    train_err[mode][t] += np.mean(a != y[train])
                    test_err[mode][t] += np.mean(b != y[test])
                if mode == "full":
                    alpha = np.array(model.alphas[:T])
                    feature = np.array([s.feature for s in model.stumps[:T]])
                    share += [alpha[feature == j].sum() / alpha.sum() for j in range(len(FEATURES))]
    n = REPEATS * FOLDS
    curve = pd.DataFrame({f"{m}_{k}": 100 * e[m] / n for m in ("slide", "full")
                          for k, e in (("train", train_err), ("test", test_err))},
                         index=pd.RangeIndex(1, T_MAX + 1, name="T"))
    curve.round(3).to_csv(OUT / "rounds.csv")
    share = pd.Series(100 * share / n, FEATURES, name="alpha_share_%").sort_values(ascending=False)
    share.round(1).to_csv(OUT / "feature_share.csv", index_label="feature")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, mode in zip(axes, ("slide", "full")):
        ax.plot(curve.index, curve[f"{mode}_train"], "--", color=COLORS[mode], label="train")
        ax.plot(curve.index, curve[f"{mode}_test"], color=COLORS[mode], label="test")
        ax.set(title=LABELS[mode], xlabel="Rounds T")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Error rate (%)")
    axes[0].set_ylim(0)
    save(fig, "rounds.png")

    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.barh(share.index[::-1], share[::-1], color=COLORS["full"])
    ax.bar_label(bars, fmt="%.0f%%", padding=3)
    ax.set_xlabel("Share of total alpha (%)")
    save(fig, "feature_share.png")
    return curve.loc[[1, 10, 50, 100, 200]].round(3), share.round(1)


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    X, y = load()
    print(f"{len(y)} notes, {y.sum()} forged\n")
    print(compare_models(X, y).to_string(), "\n")
    print(label_noise(X, y).to_string(), "\n")
    print(label_swap(X, y).to_string(), "\n")
    curve, share = rounds_and_features(X, y)
    print(curve.to_string(), "\n")
    print(share.to_string())


if __name__ == "__main__":
    main()
