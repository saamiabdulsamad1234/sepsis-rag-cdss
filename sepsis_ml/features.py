"""Hourly ICU rows -> features and labels, using only data available at each hour.

Input: one row per stay per hour, sorted or not, with columns
    subject_id, stay_id, hour          hour 0 = ICU admission, consecutive integers
    onset_hour                         Sepsis-3 onset hour for the stay; blank if never septic
    <VARIABLES>                        value measured that hour; blank if not measured
Do not fill gaps before this step.
"""
import numpy as np
import pandas as pd

VARIABLES = ["heart_rate", "sbp", "map", "resp_rate", "temperature_c", "spo2", "gcs",
             "wbc", "platelets", "creatinine", "bilirubin", "lactate", "bun", "glucose"]
KEYS = ["subject_id", "stay_id", "hour", "onset_hour"]


def validate(df: pd.DataFrame) -> None:
    missing = set(KEYS + VARIABLES) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df.duplicated(["stay_id", "hour"]).any():
        raise ValueError("more than one row for a stay-hour")
    if (df.groupby("stay_id")["subject_id"].nunique() > 1).any():
        raise ValueError("a stay belongs to more than one subject")
    if (df.groupby("stay_id")["onset_hour"].nunique(dropna=False) > 1).any():
        raise ValueError("onset_hour must be constant within a stay")
    hours = df.groupby("stay_id")["hour"].agg(["min", "max", "size"])
    if (hours["max"] - hours["min"] + 1 != hours["size"]).any():
        raise ValueError("hours must be consecutive within each stay")


def build(df: pd.DataFrame, horizon: int = 6, window: int = 6, min_hour: int = 4) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns features X, label y (onset within the next `horizon` hours), and subject groups.

    Rows at or after onset are dropped: predicting sepsis that has already begun is not prediction.
    For septic stays, `onset_hour` is used only for the label and that filter, never as a feature.
    """
    validate(df)
    df = df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    stay = df["stay_id"]
    cols = {"hour": df["hour"].astype(float)}
    for v in VARIABLES:
        raw = df[v].astype(float)
        filled = raw.groupby(stay).ffill()
        roll = raw.groupby(stay).rolling(window, min_periods=1)
        cols[f"{v}_last"] = filled
        for stat in ("mean", "min", "max"):
            cols[f"{v}_{stat}{window}h"] = getattr(roll, stat)().reset_index(level=0, drop=True)
        cols[f"{v}_delta{window}h"] = filled - filled.groupby(stay).shift(window)
        cols[f"{v}_hours_since"] = df["hour"] - df["hour"].where(raw.notna()).groupby(stay).ffill()
    X = pd.DataFrame(cols)
    until = df["onset_hour"] - df["hour"]
    y = ((until > 0) & (until <= horizon)).astype(int)
    keep = (df["hour"] >= min_hour) & (df["onset_hour"].isna() | (until > 0))
    return X[keep].astype(np.float32), y[keep], df["subject_id"][keep]
