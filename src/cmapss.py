from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


CMAPSS_COLUMN_NAMES = [
    "unit",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]


@dataclass(frozen=True)
class CmapssPaths:
    root: Path

    @property
    def train_path(self) -> Path:
        return self.root / "train_FD001.txt"

    @property
    def test_path(self) -> Path:
        return self.root / "test_FD001.txt"

    @property
    def rul_path(self) -> Path:
        return self.root / "RUL_FD001.txt"


def load_cmapss_split(txt_path: Path) -> pd.DataFrame:
    df = pd.read_csv(txt_path, sep=r"\s+", header=None)
    if df.shape[1] < len(CMAPSS_COLUMN_NAMES):
        raise ValueError(
            f"Unexpected column count for {txt_path}. got={df.shape[1]} expected>={len(CMAPSS_COLUMN_NAMES)}"
        )

    df = df.iloc[:, : len(CMAPSS_COLUMN_NAMES)].copy()
    df.columns = CMAPSS_COLUMN_NAMES
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def compute_rul_for_train(df_train: pd.DataFrame) -> pd.Series:
    max_cycle = df_train.groupby("unit")["cycle"].transform("max")
    return max_cycle - df_train["cycle"]


def load_rul_file(rul_path: Path) -> np.ndarray:
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=int)
    return rul


def compute_rul_for_test(df_test: pd.DataFrame, rul_last: np.ndarray) -> pd.Series:
    units = np.sort(df_test["unit"].unique())
    if len(rul_last) != len(units):
        raise ValueError(
            f"RUL file length mismatch. rul_len={len(rul_last)} test_units={len(units)}"
        )

    # Map unit -> provided RUL at last observed cycle
    unit_to_rul_last = {int(unit): int(rul_last[i]) for i, unit in enumerate(units)}

    last_cycle = df_test.groupby("unit")["cycle"].transform("max")
    rul_last_series = df_test["unit"].map(unit_to_rul_last)
    # For each cycle t: RUL(t) = RUL(last) + (cycle_last - cycle_t)
    return rul_last_series + (last_cycle - df_test["cycle"])


def add_labels(
    df: pd.DataFrame,
    rul: pd.Series,
    horizon_cycles: int,
) -> pd.DataFrame:
    out = df.copy()
    out["rul"] = rul.astype(int)
    out["label"] = (out["rul"] <= int(horizon_cycles)).astype(int)
    return out


def rolling_featurize(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int,
) -> pd.DataFrame:
    if window < 2:
        raise ValueError("window must be >= 2")

    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)

    feats = [df[["unit", "cycle", "rul", "label"]].copy()]

    g = df.groupby("unit", sort=False)

    for col in feature_cols:
        r = g[col].rolling(window=window, min_periods=window)
        feats.append(r.mean().reset_index(level=0, drop=True).rename(f"{col}_mean_w{window}"))
        feats.append(r.std(ddof=0).reset_index(level=0, drop=True).rename(f"{col}_std_w{window}"))
        feats.append(r.min().reset_index(level=0, drop=True).rename(f"{col}_min_w{window}"))
        feats.append(r.max().reset_index(level=0, drop=True).rename(f"{col}_max_w{window}"))

    feature_df = pd.concat(feats, axis=1)
    feature_df = feature_df.dropna().reset_index(drop=True)
    return feature_df


def default_feature_columns() -> list[str]:
    # Common baseline: only sensors
    return [f"sensor_{i}" for i in range(1, 22)]
