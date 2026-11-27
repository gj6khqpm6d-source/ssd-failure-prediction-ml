"""Standard SHAP plots (shap library) for the MB1 model, plus the four-vote bar chart.

    python -m src.shap_plots          (after run.py has saved models/2019-11/MB1.joblib, and
                                       python -m src.experiment_wefr_ci for the bar chart)

Uses the SAVED November-2019 Random Forest (nothing is retrained) on November test rows:
every failing drive on its highest-score day + 1,500 held-out healthy drive-days.
  shap_beeswarm_MB1.png   one dot per drive per factor: colour = factor value, position = push on the score
  shap_bar_MB1.png        factor score = mean |SHAP| over those drives
  shap_waterfall_MB1_1991.png   one alarmed drive, from the average score to its own score
  wefr_bar_MB1.png        PR-AUC per feature set with 95% bootstrap intervals
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ROOT, load_config
from src.figures import BLUE, INK, INK2, MUTED, NEUTRAL_MARK, SMART, feature_label
from src.train import assign_pools, eval_rows, in_period, period_for_month

MODEL, MONTH, DISK, DAY = "MB1", "2019-11", 1991, "2019-11-14"
plt.rcParams.update({"font.family": "Segoe UI", "figure.facecolor": "white", "savefig.facecolor": "white"})


def short(f: str) -> str:
    """Readable feature name for the shap plots: 'Runtime bad blocks · 30-day change (raw)'."""
    lab = feature_label(f)
    return lab if f.startswith("n_") or len(f.split("_")) > 2 else lab + " (raw)"


def explanation(cfg) -> tuple[shap.Explanation, pd.DataFrame, dict]:
    bundle = joblib.load(ROOT / cfg["paths"]["models"] / MONTH / f"{MODEL}.joblib")
    feats, pipe = bundle["features"], bundle["estimator"]
    t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{MODEL}.parquet"), cfg)
    te = eval_rows(in_period(t, period_for_month(MONTH, cfg)["test"])).reset_index(drop=True)
    te["score"] = pipe.predict_proba(te[feats])[:, 1]
    fail = te[te["label"] == 1].sort_values("score").groupby("disk_id").tail(1)
    healthy = te[te["days_to_failure"].isna()]
    healthy = healthy.sample(min(1500, len(healthy)), random_state=cfg["seed"])
    rows = pd.concat([fail, healthy], ignore_index=True)
    X = pd.DataFrame(pipe[:-1].transform(rows[feats]), columns=feats)
    ex = shap.TreeExplainer(pipe[-1])
    sv = ex.shap_values(X.to_numpy(), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    base = ex.expected_value
    base = float(base[1] if np.ndim(base) else base)
    e = shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=X.to_numpy(),
                         feature_names=[short(f) for f in feats])
    return e, rows, bundle


def by_attribute(e: shap.Explanation, feats: list[str], rows: pd.DataFrame) -> shap.Explanation:
    """One factor per SMART attribute: SHAP of its raw, normalised and window features summed (SHAP is
    additive); the colour value is the attribute's raw reading (normalised if the model has no raw one)."""
    ids = sorted({f.split("_")[1] for f in feats}, key=int)
    vals = np.column_stack([e.values[:, [j for j, f in enumerate(feats) if f.split("_")[1] == a]].sum(axis=1)
                            for a in ids])
    data = np.column_stack([rows[f"r_{a}"].to_numpy(float) if f"r_{a}" in rows else rows[f"n_{a}"].to_numpy(float)
                            for a in ids])
    names = [f"{SMART.get(a, f'SMART {a}')} (SMART {a})" for a in ids]
    return shap.Explanation(values=vals, base_values=e.base_values, data=data, feature_names=names)


def finish(fig, title: str, subtitle: str, out):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=10, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


def main():
    cfg = load_config()
    fig_dir = ROOT / cfg["paths"]["reports"] / "week3" / "figures"
    e, rows, bundle = explanation(cfg)
    n_fail = int((rows["label"] == 1).sum())
    g = by_attribute(e, bundle["features"], rows)
    is_fail = (rows["label"] == 1).to_numpy()
    order = np.argsort(-np.abs(g.values[is_fail]).mean(axis=0))      # rank factors by their effect on FAILING drives
    k = g.values.shape[1]

    shap.plots.beeswarm(g, max_display=k, order=order, show=False, plot_size=(10, 6.2))
    fig = plt.gcf()
    fig.subplots_adjust(top=0.84)
    finish(fig, "SHAP summary: how each SMART factor pushes the fail score",
           f"{MODEL}, Nov 2019 test month: {n_fail} failing drives (highest-score day) + 1,500 healthy drive-days; "
           "each dot is one drive. Red = high reading; right of 0\n= pushes toward \"will fail\". Factors ranked by "
           "their effect on failing drives: any bad blocks or reallocated sectors push the score up hard.",
           fig_dir / f"shap_beeswarm_{MODEL}.png")

    shap.plots.bar(g[is_fail], max_display=k, order=order, show=False)
    fig = plt.gcf()
    fig.set_size_inches(10, 6.2)
    fig.subplots_adjust(top=0.84)
    finish(fig, "SHAP factor scores: which SMART factors the model relies on",
           f"Factor score = mean |SHAP value| over the {n_fail} failing drives (Nov 2019): the average size of a "
           "factor's push on their fail score.\nEach SMART attribute's raw, normalised and trend features are "
           "summed into one factor.",
           fig_dir / f"shap_bar_{MODEL}.png")

    i = rows.index[(rows["disk_id"] == DISK) & (rows["ds"] == pd.Timestamp(DAY))]
    if len(i):
        shap.plots.waterfall(e[int(i[0])], max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 6.2)
        fig.subplots_adjust(top=0.84)
        finish(fig, f"Why drive {DISK} was flagged: SHAP waterfall",
               f"{MODEL}, {pd.Timestamp(DAY):%d %b %Y}; the drive failed the next day. Starting from the average "
               f"score E[f(X)], each SMART factor adds its push;\nthe result f(x) is the drive's own fail score "
               f"(ALARM threshold {bundle['alarm_threshold']:.2f}).",
               fig_dir / f"shap_waterfall_{MODEL}_{DISK}.png")
    else:
        print(f"drive {DISK} on {DAY} is not among the explained rows")

    # ---- four votes: plain bar chart with 95% bootstrap intervals
    r = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_ci.csv")
    names = {"random 30 (mean of 3)": "30 random\nfeatures", "XGBoost gain only": "XGBoost\nvote only",
             "Spearman only": "Spearman\nvote only", "Pearson only": "Pearson\nvote only",
             "RF importance only": "RF importance\nvote only", "WEFR top 30": "Four votes\ncombined",
             "all features": "All 111\nfeatures"}
    r = r.set_index("variant").loc[list(names)].reset_index()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    cols = [BLUE if v == "WEFR top 30" else ("#8f8e88" if v == "all features" else NEUTRAL_MARK) for v in r["variant"]]
    err = [r["pr_auc"] - r["pr_auc_lo"], r["pr_auc_hi"] - r["pr_auc"]]
    ax.bar(range(len(r)), r["pr_auc"], width=0.62, color=cols, zorder=3)
    ax.errorbar(range(len(r)), r["pr_auc"], yerr=err, fmt="none", ecolor=INK2, elinewidth=1, capsize=4, zorder=4)
    for x, v in enumerate(r["pr_auc"]):
        ax.text(x, r["pr_auc_hi"].iloc[x] + 0.0015, f"{v:.3f}", ha="center", fontsize=10, color=INK,
                fontweight="semibold" if r["variant"].iloc[x] == "WEFR top 30" else "normal")
    ax.set_xticks(range(len(r)), [names[v] for v in r["variant"]], fontsize=9.5, color=INK2)
    ax.set_ylabel("PR-AUC (higher = better ranking of failing drives)", fontsize=9.5, color=MUTED)
    ax.set_ylim(0, 0.095)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    fig.subplots_adjust(top=0.8, bottom=0.14)
    finish(fig, "Combining the four votes beats every single vote",
           f"{MODEL}, Sep–Nov 2019, same Random Forest and time split; only the feature set changes. Error bars: 95% "
           "interval (300 bootstrap resamples of drives).\nFour votes vs a single vote: +6% to +13%; vs random "
           "features: +22%; vs all 111 features: no clear difference, with 30 features.",
           ROOT / cfg["paths"]["reports"] / "week2" / "figures" / f"wefr_bar_{MODEL}.png")


def plot_k(cfg, model=MODEL):
    """Feature-selection comparison: score vs number of features kept, one line per method."""
    path = ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_k.csv"
    if not path.exists():
        print("run python -m src.experiment_wefr_k first")
        return
    r = pd.read_csv(path)
    r = r[r["drive_model"] == model]
    style = {"Four votes combined": ("#2a78d6", 3.0, 5), "Pearson only": ("#eb6834", 1.6, 3),
             "Spearman only": ("#1baf7a", 1.6, 3), "RF importance only": ("#eda100", 1.6, 3),
             "XGBoost gain only": ("#e87ba4", 1.6, 3), "Random features": ("#9b9a94", 1.6, 2)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, col, lab in [(axes[0], "pr_auc", "PR-AUC (ranking quality, no threshold)"),
                         (axes[1], "f05", "F0.5 at the validation threshold (paper's metric)")]:
        for name, (c, lw, z) in style.items():
            d = r[r["method"] == name].sort_values("k")
            ax.plot(d["k"], d[col], color=c, lw=lw, marker="o", ms=5 if lw > 2 else 3.5, zorder=z,
                    label=name, solid_capstyle="round")
        ax.axvline(30, color="#c3c2b7", lw=1, zorder=1)
        ks = sorted(r["k"].unique())
        ax.set_xticks(ks, [str(k) if k != max(ks) else f"all\n{k}" for k in ks], fontsize=9, color=MUTED)
        ax.set_xlabel("Number of features kept (top k of each ranking)", fontsize=9.5, color=MUTED)
        ax.set_title(lab, loc="left", fontsize=11, color=INK)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        lo = ax.get_ylim()[0]
        ax.text(30.8, lo + (ax.get_ylim()[1] - lo) * 0.02, "k = 30 (used\nin this project)", fontsize=8.5,
                color=MUTED, va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.825), ncol=6, frameon=False, fontsize=9.5,
               handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(top=0.69, bottom=0.14, wspace=0.18, left=0.06, right=0.98)
    finish(fig, "Feature-selection comparison: the four votes rank best at 30–45 features",
           f"{model}, Random Forest retrained for Sep, Oct and Nov 2019 with the top k features of each ranking "
           "(random: mean of 3 draws). Left: the four votes\n(blue) give the best PR-AUC at 10, 30 and 45 features, "
           "are level with the others at 15–20, and from 60 up every method converges. Right: at a fixed\n"
           "threshold the lines cross, because F0.5 differences of about ±0.02 are within run-to-run noise.",
           ROOT / cfg["paths"]["reports"] / "week2" / "figures" / f"wefr_k_{model}.png")


if __name__ == "__main__":
    import sys
    if "--k" in sys.argv:
        plot_k(load_config())
    else:
        main()
