"""Load the UCI Banknote Authentication data."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "banknote_authentication.csv"
FEATURES = ["variance", "skewness", "curtosis", "entropy"]


def load():
    """Return X, y without exact duplicate rows. Label 1 is treated as forged."""
    df = pd.read_csv(DATA, header=None, names=FEATURES + ["label"]).drop_duplicates()
    return df[FEATURES].to_numpy(float), df["label"].to_numpy(int)
