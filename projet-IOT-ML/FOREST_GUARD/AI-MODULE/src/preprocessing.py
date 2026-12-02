"""
FOREST GUARD - reusable preprocessing functions.

Used by:
    - notebooks/02_Preprocessing.ipynb
    - notebooks/03_Model_Training.ipynb
    - src/predict.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
# Scenario A: all features (benchmark)
ALL_FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
# Scenario B: only what the IoT sensors can really measure
SENSOR_FEATURES = ["Temperature", "RH", "Ws", "Rain"]

TARGET = "target"            # 1 = fire, 0 = not fire
DATE_COLS = ["day", "month", "year"]
RANDOM_STATE = 42


def get_features(scenario: str = "sensor") -> list:
    """Return the feature list: 'all' (scenario A) or 'sensor' (scenario B)."""
    if scenario == "all":
        return ALL_FEATURES.copy()
    if scenario == "sensor":
        return SENSOR_FEATURES.copy()
    raise ValueError("scenario must be 'all' or 'sensor'")


# ----------------------------------------------------------------------
# Loading & cleaning
# ----------------------------------------------------------------------
def load_raw_dataset(path) -> pd.DataFrame:
    """Read the Algerian Forest Fires CSV (2 regions in one file) and return a
    DataFrame with a 'Region' column. Separator and repeated header rows are removed.
    Values are still strings except for what pandas parsed; see clean_dataset()."""
    raw = pd.read_csv(Path(path), skiprows=1, skipinitialspace=True,
                      encoding="utf-8-sig", dtype=str)
    raw.columns = raw.columns.str.strip()

    sep = raw.index[raw["day"].str.contains("Sidi", case=False, na=False)]
    split_at = sep[0] if len(sep) else len(raw)
    raw["Region"] = np.where(raw.index < split_at, "Bejaia", "Sidi Bel-abbes")

    is_data_row = raw["day"].str.strip().str.isdigit().fillna(False)
    return raw[is_data_row].reset_index(drop=True)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Convert types, build the binary target, drop corrupted rows."""
    df = df.copy()

    for col in DATE_COLS + ALL_FEATURES:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")

    df["Classes"] = df["Classes"].astype(str).str.strip().str.lower()
    df["Classes"] = df["Classes"].replace({"": np.nan, "nan": np.nan})

    df = df.dropna(subset=ALL_FEATURES + ["Classes"]).reset_index(drop=True)
    df[TARGET] = (df["Classes"] == "fire").astype(int)
    return df


def load_and_clean(path) -> pd.DataFrame:
    """Shortcut: load_raw_dataset + clean_dataset."""
    return clean_dataset(load_raw_dataset(path))


# ----------------------------------------------------------------------
# Feature analysis helpers
# ----------------------------------------------------------------------
def highly_correlated_pairs(df: pd.DataFrame, features=None, threshold: float = 0.9) -> pd.DataFrame:
    """List the feature pairs with |correlation| >= threshold."""
    features = features or ALL_FEATURES
    corr = df[features].corr().abs()
    rows = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            if corr.loc[a, b] >= threshold:
                rows.append({"feature_1": a, "feature_2": b, "abs_corr": round(corr.loc[a, b], 3)})
    return pd.DataFrame(rows, columns=["feature_1", "feature_2", "abs_corr"])


# ----------------------------------------------------------------------
# Split & scaling
# ----------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Stratified train/test split on the target. Returns (train_df, test_df)."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_X_y(df: pd.DataFrame, scenario: str = "sensor"):
    """Return X (selected features) and y (target) for a scenario."""
    return df[get_features(scenario)], df[TARGET]


def make_scaler() -> StandardScaler:
    """A fresh StandardScaler. Put it INSIDE a sklearn Pipeline so that it is fitted
    on the training folds only (no leakage), e.g.:
        Pipeline([("scaler", make_scaler()), ("model", LogisticRegression())])
    """
    return StandardScaler()
