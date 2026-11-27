"""Feature-selection comparison curve: performance vs number of features kept, one line per method.

    python -m src.experiment_wefr_k --models MB1

The standard way to compare feature-selection methods (the WEFR paper compares F0.5 against the share of
features kept; scikit-learn's RFECV example plots score vs number of features). For each test month
(Sep / Oct / Nov 2019, Week-2 protocol: retrain on the past, held-out healthy drives, threshold from
validation) and each ranking method, keep the top k features and train the same Random Forest:
  methods  four votes combined (WEFR mean rank), Pearson, Spearman, RF importance, XGBoost gain, random (3 draws)
  k        5, 10, 15, 20, 30, 45, 60, 80, all
The rankings are computed once per month on training rows only. Output: reports/week2/experiment_wefr_k.csv
(per drive model, method and k: PR-AUC averaged over months; precision / recall / F0.5 summed over months).
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate import DriveCurve, best_f05_threshold, fbeta, row_metrics
from src.feature_select import wefr_rank
from src.train import assign_pools, downsample_train, eval_rows, in_period, make_models, monthly_periods, train_rows

KS = [5, 10, 15, 20, 30, 45, 60, 80]
METHODS = {"Four votes combined": "mean_rank", "Pearson only": "pearson", "Spearman only": "spearman",
           "RF importance only": "rf_importance", "XGBoost gain only": "xgb_importance"}
RANDOM_DRAWS = 3


def run(model: str, cfg: dict) -> list[dict]:
    seed = cfg["seed"]
    t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{model}.parquet"), cfg)
    feats = [c for c in t.columns if c.startswith(("r_", "n_"))]
    ks = [k for k in KS if k < len(feats)] + [len(feats)]
    rows = []
    for p in monthly_periods(cfg):
        tr = downsample_train(train_rows(in_period(t, p["train"])), cfg["train"]["healthy_to_failed_ratio"], seed)
        va, te = eval_rows(in_period(t, p["valid"])), eval_rows(in_period(t, p["test"]))
        ranks = wefr_rank(tr[feats], tr["label"], seed, n_estimators=100, min_samples_leaf=5, max_rows=200_000)
        orders = {name: list(ranks[col].sort_values(kind="mergesort").index) for name, col in METHODS.items()}
        rng = np.random.default_rng(seed)
        for d in range(RANDOM_DRAWS):
            orders[f"Random #{d + 1}"] = list(rng.permutation(feats))
        cache = {}                                                    # k = all features is the same model for every method
        for name, order in orders.items():
            for k in ks:
                sel = order[:k]
                key = frozenset(sel)
                t0 = time.time()
                if key not in cache:
                    m = make_models(seed)["random_forest"].fit(tr[sel], tr["label"])
                    s_va, s_te = m.predict_proba(va[sel])[:, 1], m.predict_proba(te[sel])[:, 1]
                    c_va, c_te = DriveCurve(va, s_va), DriveCurve(te, s_te)
                    a = c_te.at(best_f05_threshold(c_va))
                    cache[key] = {"tp": a["tp"][0], "fp": a["fp"][0], "failed": c_te.positives,
                                  "row_pr_auc": row_metrics(te, s_te)["row_pr_auc"]}
                rows.append({"drive_model": model, "month": p["month"], "method": name, "k": k, **cache[key]})
            print(f"    {model} {p['month']} {name:20s} done  ({time.time() - t0:4.0f}s last fit)", flush=True)
    return rows


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    r = r.assign(method=r["method"].where(~r["method"].str.startswith("Random"), "Random features"))
    # random draws: average the per-draw results first, so each (month, k) counts once
    r = r.groupby(["drive_model", "month", "method", "k"], sort=False).mean(numeric_only=True).reset_index()
    g = (r.groupby(["drive_model", "method", "k"], sort=False)
          .agg(tp=("tp", "sum"), fp=("fp", "sum"), failed=("failed", "sum"), pr_auc=("row_pr_auc", "mean"),
               pr_auc_min=("row_pr_auc", "min"), pr_auc_max=("row_pr_auc", "max")).reset_index())
    g["precision"] = (g["tp"] / (g["tp"] + g["fp"])).fillna(0)
    g["recall"] = g["tp"] / g["failed"]
    g["f05"] = [fbeta(p, q) for p, q in zip(g["precision"], g["recall"])]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["MB1"])
    args = ap.parse_args()
    cfg = load_config()
    rows = []
    for m in args.models:
        rows += run(m, cfg)
    raw = pd.DataFrame(rows)
    raw.to_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_k_by_month.csv", index=False)
    g = summarise(raw)
    g.round(4).to_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_k.csv", index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
