import json
import sys

import numpy as np
import pandas as pd
import pytest

from sepsis_ml import train
from sepsis_ml.features import VARIABLES, build


def synthetic(subjects=300, hours=30, signal=True, seed=0):
    """Invented data to test the code. Its scores say nothing about real patients."""
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(subjects):
        onset = int(rng.integers(10, 28)) if rng.random() < 0.35 else np.nan
        d = pd.DataFrame({"subject_id": s // 2, "stay_id": s, "hour": np.arange(hours), "onset_hour": onset})
        for v in VARIABLES:
            x = rng.normal(0, 1, hours)
            if signal and v in ("lactate", "heart_rate") and onset == onset:
                x += 4 * ((d["hour"] > onset - 7) & (d["hour"] < onset))
            d[v] = np.where(rng.random(hours) < 0.4, np.nan, x)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test_labels_and_exclusions():
    df = synthetic(4)
    df.loc[df.stay_id == 0, "onset_hour"] = 20
    df.loc[df.stay_id == 1, "onset_hour"] = np.nan
    X, y, _ = build(df, horizon=6)
    assert X[df.loc[X.index].stay_id == 0].hour.max() == 19
    s0 = y[df.loc[y.index].stay_id == 0]
    assert s0.tolist() == [0] * 10 + [1] * 6  # hours 4-13, then 14-19
    assert y[df.loc[y.index].stay_id == 1].sum() == 0


def test_features_do_not_see_the_future():
    df = synthetic(6)
    df["onset_hour"] = np.nan
    before, _, _ = build(df)
    changed = df.copy()
    changed.loc[changed.hour > 15, VARIABLES] = 999.0
    after, _, _ = build(changed)
    past = before.hour <= 15
    pd.testing.assert_frame_equal(before[past], after[past])
    assert not before[~past].equals(after[~past])


def test_features_do_not_cross_stays():
    df = synthetic(2)
    alone, _, _ = build(df[df.stay_id == 1].copy())
    both, _, _ = build(df)
    pd.testing.assert_frame_equal(alone.reset_index(drop=True), both.tail(len(alone)).reset_index(drop=True))


def test_no_subject_in_two_splits():
    _, y, g = build(synthetic())
    a, b, c = (set(g.iloc[i]) for i in train.split(y, g, 0))
    assert not (a & b or a & c or b & c) and len(a | b | c) == g.nunique()


@pytest.mark.parametrize("break_it", [
    lambda d: d.drop(columns="lactate"),
    lambda d: pd.concat([d, d.head(1)]),
    lambda d: d.drop(index=5),
    lambda d: d.assign(onset_hour=np.where(d.hour == 3, 9, 20)),
])
def test_bad_input_is_rejected(break_it):
    with pytest.raises(ValueError):
        build(break_it(synthetic(2)))


def test_learns_signal_but_not_noise():
    good, _ = train.run(synthetic(), n_boot=50)
    noise, _ = train.run(synthetic(signal=False), n_boot=50)
    assert good["test_results"]["xgboost"]["auroc"] > 0.8
    assert noise["test_results"]["xgboost"]["auroc"] < 0.68
    assert good["test_results"]["prevalence_baseline"]["auroc"] == 0.5


def test_command_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    synthetic(120).to_csv("h.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["train", "h.csv"])
    train.main()
    out = json.loads((tmp_path / "results/metrics.json").read_text())
    cm = out["test_results"]["xgboost"]["confusion_matrix"]
    assert sum(cm.values()) == out["data"]["test"]["rows"]
