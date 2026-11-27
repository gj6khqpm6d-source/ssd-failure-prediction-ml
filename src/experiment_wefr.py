"""Ablation: does WEFR feature selection (the four votes) help, and does combining the votes beat one vote?

    python -m src.experiment_wefr --models MB1

Same protocol as Week 2 for every variant: test months Sep/Oct/Nov 2019, retrain on the past each month,
held-out healthy drives, healthy rows downsampled in training only, threshold chosen on validation only,
Random Forest with the paper's settings. Only the feature set changes:

  all features        every raw / normalised SMART column and window feature (no selection)
  WEFR top 30         mean rank of the four votes (Pearson, Spearman, RF importance, XGBoost gain)
  <one vote> top 30   the top 30 of a single method - is the combination better than any one vote?
  random 30           30 features drawn at random (3 draws, averaged) - is selection better than chance?

The four votes are computed once per month on the training rows only, so every variant sees the same
ranking information. Output: reports/week2/experiment_wefr.csv (summed over the three test months).
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate import DriveCurve, best_f05_threshold, fbeta, row_metrics, threshold_for_precision
from src.feature_select import wefr_rank
from src.train import assign_pools, downsample_train, eval_rows, in_period, make_models, monthly_periods, train_rows

SINGLE = {"Pearson only": "pearson", "Spearman only": "spearman",
          "RF importance only": "rf_importance", "XGBoost gain only": "xgb_importance"}
RANDOM_DRAWS = 3


def feature_sets(ranks: pd.DataFrame, feats: list[str], top_k: int, seed: int) -> dict[str, list[str]]:
    """Every variant's feature list, built from the same per-method ranks (best = rank 1)."""
    sets = {"all features": list(feats), "WEFR top 30": list(ranks.index[:top_k])}
    for name, col in SINGLE.items():
        sets[name] = list(ranks[col].sort_values(kind="mergesort").index[:top_k])
    rng = np.random.default_rng(seed)
    for i in range(RANDOM_DRAWS):
        sets[f"random 30 #{i + 1}"] = list(rng.choice(feats, top_k, replace=False))
    return sets


def run(model: str, cfg: dict) -> list[dict]:
    seed, top_k = cfg["seed"], cfg["select"]["top_k"]
    t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet"), cfg)
    feats = [c for c in t.columns if c.startswith(("r_", "n_"))]
    rows, saved = [], []
    for p in monthly_periods(cfg):
        tr = downsample_train(train_rows(in_period(t, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
        va, te = eval_rows(in_period(t, p["valid"])), eval_rows(in_period(t, p["test"]))
        keep = te[["disk_id", "ds", "label", "weight"]].assign(month=p["month"]).reset_index(drop=True)
        # same ranking call as experiment_rrf.py, so "WEFR top 30" here equals its "mean rank" row
        ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
        for name, sel in feature_sets(ranks, feats, top_k, seed).items():
            t0 = time.time()
            m = make_models(seed)["random_forest"].fit(tr[sel], tr["label"])
            s_va, s_te = m.predict_proba(va[sel])[:, 1], m.predict_proba(te[sel])[:, 1]
            keep[name] = s_te.astype("float32")
            c_va, c_te = DriveCurve(va, s_va), DriveCurve(te, s_te)
            for thr_rule, thr in [("best F0.5", best_f05_threshold(c_va)),
                                  ("precision>=50%", threshold_for_precision(c_va, cfg["evaluate"]["target_precision"]))]:
                a = c_te.at(thr)
                rows.append({"drive_model": model, "month": p["month"], "features": name, "n_features": len(sel),
                             "threshold_rule": thr_rule, "tp": a["tp"][0], "fp": a["fp"][0],
                             "failed": c_te.positives, "row_pr_auc": row_metrics(te, s_te)["row_pr_auc"]})
            print(f"    {model} {p['month']} {name:20s} {len(sel):3d} features  {time.time() - t0:5.0f}s", flush=True)
        saved.append(keep)
    # every variant's test scores, for the bootstrap confidence intervals in src/experiment_wefr_ci.py
    pd.concat(saved, ignore_index=True).to_parquet(
        ROOT / cfg["paths"]["processed"] / f"wefr_ablation_scores_{model}.parquet", index=False)
    return rows


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    """Sum counts over the test months; average the random draws into one 'random 30' row."""
    g = (r.groupby(["drive_model", "features", "threshold_rule"], sort=False)
          .agg(n_features=("n_features", "first"), tp=("tp", "sum"), fp=("fp", "sum"), failed=("failed", "sum"),
               row_pr_auc=("row_pr_auc", "mean")).reset_index())
    g["precision"] = (g["tp"] / (g["tp"] + g["fp"])).fillna(0)
    g["recall"] = g["tp"] / g["failed"]
    g["f05"] = [fbeta(p, q) for p, q in zip(g["precision"], g["recall"])]
    rnd = g[g["features"].str.startswith("random 30")]
    mean = (rnd.groupby(["drive_model", "threshold_rule"], sort=False)
               [["n_features", "tp", "fp", "failed", "row_pr_auc", "precision", "recall", "f05"]].mean()
               .reset_index().assign(features=f"random 30 (mean of {RANDOM_DRAWS})"))
    return pd.concat([g[~g["features"].str.startswith("random 30")], mean], ignore_index=True)[g.columns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["MB1"])
    args = ap.parse_args()
    cfg = load_config()
    rows = []
    for m in args.models:
        rows += run(m, cfg)
    g = summarise(pd.DataFrame(rows))
    out = ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr.csv"
    g.round(4).to_csv(out, index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
