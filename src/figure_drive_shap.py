"""Figure: how SHAP turns one drive's fail score into factor contributions.

    python -m src.figure_drive_shap --model MB1 --month 2019-11 --disk 1991 --day 2019-11-14

Uses the monthly model saved by `python run.py --month 2019-11` (models/<month>/<model>.joblib); nothing
is retrained. Rebuilds the drive's features for that day exactly as the fleet scoring does, then splits the
Random Forest score into:  score = average score of the training data + sum of per-feature SHAP values.
Output: reports/week3/figures/shap_drive_<model>_<disk>.png
"""
import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ROOT, load_config
from src.explain import pretty
from src.features import build_features
from src.load import read_smart
from src.score import base_columns

TOP = 8          # factors shown one by one; the rest are summed into "all other features"


def drive_shap(model: str, month: str, disk: int, day: str, cfg: dict) -> tuple[pd.Series, pd.Series, float, float]:
    """Returns (SHAP per feature, feature values, base value, model score) for one drive-day."""
    bundle = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")
    feats, pipe = bundle["features"], bundle["estimator"]
    f = cfg["features"]
    lookback = max(f["diff_windows"]) + cfg["clean"]["max_gap_fill_days"] + 1
    t = pd.Timestamp(day)
    raw_cols, norm_cols = base_columns(feats)
    df = read_smart(ROOT / cfg["paths"]["interim"] / "smart", models=[model], columns=raw_cols + norm_cols,
                    start=str((t - pd.Timedelta(days=lookback)).date()), end=str(t.date()), disk_ids=[disk])
    x = build_features(df, raw_cols, norm_cols, f["diff_windows"], f["rolling_max_window"],
                       cfg["clean"]["max_gap_fill_days"])
    row = x[x["ds"] == t].reindex(columns=feats)
    score = float(pipe.predict_proba(row)[:, 1][0])
    X = pd.DataFrame(pipe[:-1].transform(row), columns=feats)          # imputer step, as in score.reasons
    ex = shap.TreeExplainer(pipe[-1])
    sv = ex.shap_values(X.to_numpy(), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    base = ex.expected_value
    base = float(base[1] if np.ndim(base) else base)
    return pd.Series(sv[0], index=feats), row.iloc[0], base, score


def plot(sv: pd.Series, vals: pd.Series, base: float, score: float, title: str, out) -> None:
    order = sv.abs().sort_values(ascending=False).index
    top, rest = list(order[:TOP]), sv[order[TOP:]].sum()
    labels = [f"{pretty(c)} = {vals[c]:g}" for c in top] + [f"all other {len(order) - TOP} features"]
    contrib = [sv[c] for c in top] + [rest]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    left = base
    for i, (lab, c) in enumerate(zip(labels, contrib)):
        ax.barh(i, c, left=left, color="#eb6834" if c > 0 else "#2a78d6", height=0.62)
        ax.text(max(left, left + c) + 0.008, i, f"{c:+.3f}", va="center", fontsize=9)
        left += c
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(base, color="#888", lw=1, ls="--")
    ax.axvline(score, color="#1f1f1e", lw=1.2)
    ax.text(base, len(labels) - 0.35, f" average drive {base:.2f}", color="#666", fontsize=9, va="bottom")
    ax.text(score, len(labels) - 0.35, f"this drive {score:.2f} ", ha="right", fontsize=9, fontweight="bold",
            va="bottom")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("fail score (red pushes toward 'will fail', blue toward 'healthy')")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MB1")
    ap.add_argument("--month", default="2019-11")
    ap.add_argument("--disk", type=int, default=1991)
    ap.add_argument("--day", default="2019-11-14")
    a = ap.parse_args()
    cfg = load_config()
    sv, vals, base, score = drive_shap(a.model, a.month, a.disk, a.day, cfg)
    print(f"base {base:.3f} + sum(SHAP) {sv.sum():+.3f} = {base + sv.sum():.3f}; model score {score:.3f}")
    print(sv.sort_values(ascending=False).head(10).round(4).to_string())
    out = ROOT / cfg["paths"]["reports"] / "week3" / "figures" / f"shap_drive_{a.model}_{a.disk}.png"
    plot(sv, vals, base, score, f"Why drive {a.disk} ({a.model}) was alarmed on {a.day}: SHAP split of its fail score", out)
    print("wrote", out)


if __name__ == "__main__":
    main()
