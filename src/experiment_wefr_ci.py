"""How much does the four-vote selection change performance? Bootstrap confidence intervals.

    python -m src.experiment_wefr_ci --model MB1        (after python -m src.experiment_wefr --models MB1)

Reads every variant's test scores (data/processed/wefr_ablation_scores_<model>.parquet) and resamples
DRIVES with replacement (all of a drive's rows go in or out together, because rows of one drive are not
independent). In each resample it computes PR-AUC (weighted average precision, the Week-2 row metric) for
every variant on the SAME drives, so the difference "WEFR minus X" is paired. Output:
reports/week2/experiment_wefr_ci.csv with the estimate, 95% interval and relative change for each variant.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import ROOT, load_config

N_BOOT = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MB1")
    args = ap.parse_args()
    cfg = load_config()
    d = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"wefr_ablation_scores_{args.model}.parquet")
    variants = [c for c in d.columns if c not in ("disk_id", "ds", "label", "weight", "month")]
    randoms = [v for v in variants if v.startswith("random 30")]
    y, w = d["label"].to_numpy(), d["weight"].to_numpy(dtype="float64")
    S = {v: d[v].to_numpy() for v in variants}

    def scores(idx: np.ndarray) -> dict:
        out = {v: average_precision_score(y[idx], S[v][idx], sample_weight=w[idx]) for v in variants
               if v not in randoms}
        out["random 30 (mean of 3)"] = float(np.mean([average_precision_score(y[idx], S[v][idx], sample_weight=w[idx])
                                                      for v in randoms]))
        return out

    full = scores(np.arange(len(d)))
    codes, uniq = pd.factorize(d["disk_id"])
    rows_of = pd.Series(np.arange(len(d))).groupby(codes).apply(np.array).to_list()
    rng = np.random.default_rng(cfg["seed"])
    boot = []
    for b in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[i] for i in pick])
        boot.append(scores(idx))
        if (b + 1) % 50 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}", flush=True)
    B = pd.DataFrame(boot)
    ref = "WEFR top 30"
    rows = []
    for v in B.columns:
        diff = B[ref] - B[v]
        rel = B[ref] / B[v] - 1
        rows.append({"variant": v, "pr_auc": full[v],
                     "pr_auc_lo": B[v].quantile(0.025), "pr_auc_hi": B[v].quantile(0.975),
                     "wefr_minus_this": full[ref] - full[v],
                     "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975),
                     "wefr_relative_change": full[ref] / full[v] - 1,
                     "rel_lo": rel.quantile(0.025), "rel_hi": rel.quantile(0.975),
                     "share_of_resamples_wefr_better": float((diff > 0).mean())})
    r = pd.DataFrame(rows)
    out = ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_ci.csv"
    r.round(4).to_csv(out, index=False)
    print(f"{len(uniq):,} drives, {len(d):,} rows, {int(y.sum()):,} positive rows")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
