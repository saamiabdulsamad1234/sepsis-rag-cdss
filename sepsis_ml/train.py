"""Train and evaluate sepsis early-warning models.

    python -m sepsis_ml.train hourly.parquet

Subjects are split 60/20/20 into train, validation and test. Early stopping,
calibration and the alert threshold use validation only. Test is scored once.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sepsis_ml.features import build


def split(y: pd.Series, groups: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row positions for train, validation and test. No subject appears in two of them."""
    folds = [test for _, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, groups)]
    return np.sort(np.concatenate(folds[:3])), np.sort(folds[3]), np.sort(folds[4])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def threshold_for(y, p, sensitivity: float) -> float:
    """Highest cut-off that still reaches the target sensitivity."""
    pos = np.sort(p[np.asarray(y) == 1])[::-1]
    return float(pos[int(np.ceil(sensitivity * len(pos))) - 1])


def bootstrap(y, p, groups, n: int, seed: int) -> dict:
    """95% intervals from resampling subjects, since rows within a subject are correlated."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    rows = list(pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).indices.values())
    auroc, auprc = [], []
    for _ in range(n):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        if 0 < y[i].sum() < len(i):
            auroc.append(roc_auc_score(y[i], p[i]))
            auprc.append(average_precision_score(y[i], p[i]))
    return {k: [round(float(q), 4) for q in np.quantile(v, [0.025, 0.975])]
            for k, v in (("auroc_ci95", auroc), ("auprc_ci95", auprc))}


def evaluate(y, p, groups, cut: float, n_boot: int, seed: int) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p >= cut, labels=[0, 1]).ravel().tolist()
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        **bootstrap(y, p, groups, n_boot, seed),
        "threshold": round(cut, 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sensitivity": round(tp / (tp + fn), 4),
        "specificity": round(tn / (tn + fp), 4),
        "ppv": round(tp / (tp + fp), 4) if tp + fp else None,
    }


def run(df: pd.DataFrame, horizon=6, seed=0, sensitivity=0.8, n_boot=500):
    X, y, groups = build(df, horizon)
    tr, va, te = split(y, groups, seed)
    if any(y.iloc[i].nunique() < 2 for i in (tr, va, te)):
        raise ValueError("each split needs both classes; not enough septic subjects")
    xgb = xgboost.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=5, min_child_weight=10, subsample=0.8,
        colsample_bytree=0.6, eval_metric="aucpr", early_stopping_rounds=50, random_state=seed, n_jobs=-1,
    )
    models = {
        "prevalence_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=2000)),
        "xgboost": xgb,
    }
    results, fitted = {}, {}
    for name, model in models.items():
        extra = {"eval_set": [(X.iloc[va], y.iloc[va])], "verbose": False} if name == "xgboost" else {}
        model.fit(X.iloc[tr], y.iloc[tr], **extra)
        pv, pt = (model.predict_proba(X.iloc[i])[:, 1] for i in (va, te))
        calibrator = LogisticRegression().fit(_logit(pv), y.iloc[va])
        pv, pt = (calibrator.predict_proba(_logit(p))[:, 1] for p in (pv, pt))
        results[name] = evaluate(y.iloc[te], pt, groups.iloc[te], threshold_for(y.iloc[va], pv, sensitivity), n_boot, seed)
        fitted[name] = (model, calibrator)
    report = {
        "settings": {"horizon_hours": horizon, "seed": seed, "target_sensitivity": sensitivity,
                     "features": X.shape[1], "xgboost": xgboost.__version__, "scikit_learn": sklearn.__version__},
        "data": {part: {"rows": len(i), "subjects": int(groups.iloc[i].nunique()),
                        "positive_rate": round(float(y.iloc[i].mean()), 5)}
                 for part, i in (("train", tr), ("validation", va), ("test", te))},
        "test_results": results,
    }
    return report, fitted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="hourly table, .parquet or .csv (columns: see sepsis_ml/features.py)")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = ap.parse_args()
    df = pd.read_parquet(args.data) if args.data.suffix == ".parquet" else pd.read_csv(args.data)
    report, fitted = run(df, args.horizon, args.seed)
    report["data"]["file_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    report["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    Path("artifacts").mkdir(exist_ok=True)  # git-ignored: models trained on MIMIC must not be published here
    fitted["xgboost"][0].save_model("artifacts/xgboost.json")
    print(json.dumps(report["test_results"], indent=2))


if __name__ == "__main__":
    main()
