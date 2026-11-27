"""SHAP factor scores: which SMART factors drive the fail score, for failing vs healthy drives.

    python -m src.shap_factors --model MB1        (after python run.py has saved the monthly models)

For each test month (Sep / Oct / Nov 2019) the SAVED monthly Random Forest (models/<month>/<model>.joblib,
nothing is retrained) is explained with SHAP on that month's test rows:
  failing drives  - each drive's highest-score day in the month (the day an alarm would fire), label = 1
  healthy drives  - a random sample of held-out healthy drive-days
SHAP values of one SMART attribute's raw, normalised and window features are summed (SHAP is additive), so
each factor gets one number per drive. Per factor we report:
  push_failing   mean SHAP on failing drives   (how much it raises their score, on average); also split into
                 caught (score above that month's ALARM threshold) and missed failing drives
  push_healthy   mean SHAP on healthy drives   (usually <= 0: it keeps healthy scores low)
  top_reason     share of failing drives for which it is the single largest push toward "will fail"
Outputs: reports/week3/shap_factors_<model>.csv (one row per factor) and
         reports/week3/shap_drives_<model>.csv (per failing drive: score and its top three factors).
"""
import argparse

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import ROOT, load_config
from src.train import assign_pools, eval_rows, in_period, period_for_month

HEALTHY_SAMPLE = 1500       # healthy drive-days explained per month


def explain_month(t: pd.DataFrame, model: str, month: str, cfg: dict, rng) -> pd.DataFrame:
    bundle = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")
    feats, pipe = bundle["features"], bundle["estimator"]
    te = eval_rows(in_period(t, period_for_month(month, cfg)["test"])).reset_index(drop=True)
    te["score"] = pipe.predict_proba(te[feats])[:, 1]
    fail = te[te["label"] == 1].sort_values("score").groupby("disk_id").tail(1)       # highest-score day
    healthy = te[te["days_to_failure"].isna()]
    healthy = healthy.iloc[rng.choice(len(healthy), min(HEALTHY_SAMPLE, len(healthy)), replace=False)]
    rows = pd.concat([fail.assign(group="failing"), healthy.assign(group="healthy")], ignore_index=True)
    X = pd.DataFrame(pipe[:-1].transform(rows[feats]), columns=feats)                 # imputer, as in score.py
    sv = shap.TreeExplainer(pipe[-1]).shap_values(X.to_numpy(), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    by_attr = pd.DataFrame(sv, columns=feats).T.groupby(lambda f: f.split("_")[1]).sum().T
    by_attr.columns = [f"smart_{c}" for c in by_attr.columns]
    rows.loc[(rows["group"] == "failing") & (rows["score"] > bundle["alarm_threshold"]), "group"] = "caught"
    rows.loc[rows["group"] == "failing", "group"] = "missed"
    meta = rows[["disk_id", "ds", "group", "score"]].assign(month=month).reset_index(drop=True)
    return pd.concat([meta, by_attr.reset_index(drop=True)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MB1")
    args = ap.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{args.model}.parquet"), cfg)
    parts = []
    for month in cfg["split"]["test_months"]:
        parts.append(explain_month(t, args.model, month, cfg, rng))
        print(f"  {args.model} {month}: explained", flush=True)
    d = pd.concat(parts, ignore_index=True).fillna(0.0)      # a factor not used by one month's model counts 0
    attrs = [c for c in d.columns if c.startswith("smart_")]
    fail, healthy = d[d["group"] != "healthy"], d[d["group"] == "healthy"]
    caught, missed = d[d["group"] == "caught"], d[d["group"] == "missed"]
    top, top_c = fail[attrs].idxmax(axis=1), caught[attrs].idxmax(axis=1)
    out = pd.DataFrame({"smart_id": [a.split("_")[1] for a in attrs],
                        "push_failing": fail[attrs].mean().to_numpy(),
                        "push_caught": caught[attrs].mean().to_numpy(),
                        "push_missed": missed[attrs].mean().to_numpy(),
                        "push_healthy": healthy[attrs].mean().to_numpy(),
                        "mean_abs_all": d[attrs].abs().mean().to_numpy(),
                        "top_reason": [float((top == a).mean()) for a in attrs],
                        "top_reason_caught": [float((top_c == a).mean()) for a in attrs]})
    out["separation"] = out["push_failing"] - out["push_healthy"]
    out = out.sort_values("separation", ascending=False)
    rep = ROOT / cfg["paths"]["reports"] / "week3"
    out.round(4).to_csv(rep / f"shap_factors_{args.model}.csv", index=False)
    # per failing drive-month: score and the three largest pushes (a factor score table an engineer can read)
    drv = fail[["month", "disk_id", "ds", "group", "score"]].copy()
    ranked = [s.sort_values(ascending=False) for _, s in fail[attrs].iterrows()]
    for i in range(3):
        drv[f"factor_{i + 1}"] = [s.index[i].split("_")[1] for s in ranked]
        drv[f"push_{i + 1}"] = [s.iloc[i] for s in ranked]
    drv.round(4).to_csv(rep / f"shap_drives_{args.model}.csv", index=False)
    print(f"{len(fail)} failing drive-months ({len(caught)} caught by ALARM, {len(missed)} missed), "
          f"{len(healthy)} healthy drive-days explained")
    print("mean score: caught", round(caught["score"].mean(), 3), "missed", round(missed["score"].mean(), 3),
          "healthy", round(healthy["score"].mean(), 3))
    print(out.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
