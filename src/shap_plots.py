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
from src.figures import AXIS as AXIS_C, BLUE, INK, INK2, MUTED, NEUTRAL_MARK, SMART, feature_label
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
    if subtitle:
        fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=10, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


def dependence_groups(g: shap.Explanation, fig_dir) -> None:
    """What the standard dependence plots (Lundberg et al. Fig 4B) show, in one readable chart.

    The three-panel scatter version was hard to read: every panel had its own x scale (0-2 defects vs ~6,500
    spare blocks), the colour was a third variable, and on MB1 SMART 183 and SMART 5 are the same counter
    (identical in every row), so two panels were copies. Here there is ONE axis, the SHAP push on the fail
    score, and drives are split into the groups the scatter plots revealed:
      bad blocks       SHAP of SMART 183 + SMART 5 (additive, so their sum is the push of the shared counter),
                       drives with 0 vs 2 or more
      spare blocks     SHAP of SMART 180, drives with no remapped sectors vs drives that already have some"""
    col = {a: next(i for i, n in enumerate(g.feature_names) if n.endswith(f"(SMART {a})")) for a in ("183", "5", "180")}
    bad = g.data[:, col["183"]] > 0
    remapped = g.data[:, col["5"]] > 0
    push_bad = g.values[:, col["183"]] + g.values[:, col["5"]]
    push_spare = g.values[:, col["180"]]
    rows = [  # (group heading, row label, values, highlighted)
        ("Bad blocks (SMART 183 / 5, one counter on MB1)", "0 bad blocks", push_bad[~bad], False),
        ("Bad blocks (SMART 183 / 5, one counter on MB1)", "2 or more bad blocks", push_bad[bad], True),
        ("Spare blocks left (SMART 180)", "no blocks remapped yet", push_spare[~remapped], False),
        ("Spare blocks left (SMART 180)", "blocks already remapped", push_spare[remapped], True),
    ]
    ys = [3.6, 2.6, 1.0, 0.0]                                    # gap between the two groups
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(11, 4.7))
    fig.subplots_adjust(left=0.27, right=0.86, top=0.89, bottom=0.17)
    for (head, label, v, hot), y in zip(rows, ys):
        c = BLUE if hot else NEUTRAL_MARK
        ax.scatter(v, y + rng.uniform(-0.28, 0.28, len(v)), s=12, color=c, alpha=0.55, linewidth=0, zorder=3)
        med = float(np.median(v))
        ax.plot([med, med], [y - 0.36, y + 0.36], color=INK, lw=2.2, zorder=4, solid_capstyle="round")
        ax.text(1.01, y, f"median {med:+.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9.5,
                color=INK, fontweight="semibold" if hot else "normal")
        ax.text(-0.02, y, f"{label}  (n = {len(v):,})", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=10, color=INK2)
    for head, y in [(rows[0][0], 4.35), (rows[2][0], 1.75)]:
        ax.text(-0.02, y, head, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.5,
                color=INK, fontweight="semibold")
    ax.axvline(0, color=AXIS_C, lw=1.0, zorder=1)
    ax.set_ylim(-0.6, 4.7)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_C)
    ax.tick_params(labelsize=9, colors=MUTED, length=0)
    ax.grid(axis="x", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("SHAP value: how much this factor pushes the drive's fail score", fontsize=10, color=INK2)
    lo, hi = ax.get_xlim()
    ax.text(0, -1.25, "← toward healthy    |    toward fail →", ha="center", va="top", fontsize=9, color=MUTED,
            transform=ax.transData, clip_on=False)
    ax.text(1.01, 4.35, "one dot = one drive-day", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
            color=MUTED)
    finish(fig, "SHAP dependence: the first bad blocks switch the failure risk on", "",
           fig_dir / f"shap_dependence_{MODEL}.png")


def paper_figures(g: shap.Explanation, is_fail: np.ndarray, order: np.ndarray, fig_dir) -> None:
    """The standard SHAP figures of Lundberg et al. 2020 (Nature Machine Intelligence, 'From local explanations
    to global understanding with explainable AI for trees'):
      Fig 4A  bar chart (left) + summary beeswarm (right) side by side
      Fig 4B  dependence plots: a factor's reading vs its SHAP value, coloured by its strongest interaction
      Fig 6A  supervised clustering heatmap: one column per failing drive, rows = factors' SHAP values"""
    k = g.values.shape[1]
    # Fig 4A: global importance and its per-drive distribution
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    shap.plots.bar(g[is_fail], max_display=k, order=order, ax=a1, show=False)
    shap.plots.beeswarm(g, max_display=k, order=order, ax=a2, show=False, plot_size=None)
    # shap paints every bar and value label the same bright red; a bar is only a magnitude, so use one calm colour
    for p in a1.patches:
        p.set_color(BLUE)
    for t in a1.texts:
        t.set_color(INK2)
    a1.set_title("Mean |SHAP| on failing drives", loc="left", fontsize=11, color=INK)
    a2.set_title("Every drive (failing and healthy)", loc="left", fontsize=11, color=INK)
    a2.set_yticklabels([])                          # same factor order in both panels: names shown once, left
    fig.subplots_adjust(top=0.84, wspace=0.12, left=0.19, right=0.95)
    finish(fig, f"SHAP summary for {MODEL}: which SMART factors drive the fail score", "",
           fig_dir / f"shap_summary_{MODEL}.png")

    dependence_groups(g, fig_dir)

    # Fig 6A: supervised clustering of failing drives by their SHAP values
    shap.plots.heatmap(g[is_fail], max_display=8, show=False, plot_width=13)
    fig, ax = plt.gcf(), plt.gcf().axes[0]
    ax.set_xlabel("Failing drives, ordered by hierarchical clustering of their SHAP values", fontsize=9.5)
    fig.subplots_adjust(top=0.86)
    finish(fig, f"SHAP clustering of {int(is_fail.sum())} failing {MODEL} drives: groups that fail for the same "
                "reason", "", fig_dir / f"shap_heatmap_{MODEL}.png")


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

    paper_figures(g, is_fail, order, fig_dir)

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
    """Feature-selection comparison: PR-AUC vs number of features kept.
    Four votes in bold blue with its month-to-month range; single votes as thin grey lines; random dashed;
    all features as a reference line. Direct labels instead of a legend."""
    rep = ROOT / cfg["paths"]["reports"] / "week2"
    path = rep / "experiment_wefr_k.csv"
    if not path.exists():
        print("run python -m src.experiment_wefr_k first")
        return
    r = pd.read_csv(path)
    r = r[r["drive_model"] == model]
    singles = ["Pearson only", "Spearman only", "RF importance only", "XGBoost gain only"]
    four = r[r["method"] == "Four votes combined"].sort_values("k")
    rnd = r[r["method"] == "Random features"].sort_values("k")
    k_all = int(r["k"].max())
    all_val = float(four.loc[four["k"] == k_all, "pr_auc"].iloc[0])
    COLORS = {"Pearson only": "#eb6834", "Spearman only": "#1baf7a", "RF importance only": "#eda100",
              "XGBoost gain only": "#e87ba4"}
    RANDOM = "#9b9a94"

    fig, ax = plt.subplots(figsize=(10, 6.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.12)
    ax.set_xscale("log")
    ks = sorted(r["k"].unique())
    ax.set_xlim(4.3, k_all * 1.12)
    ax.set_ylim(0, 0.08)

    for name in singles:
        d = r[r["method"] == name].sort_values("k")
        ax.plot(d["k"], d["pr_auc"], color=COLORS[name], lw=1.6, marker="o", ms=3.5, zorder=2,
                solid_capstyle="round")
    ax.plot(rnd["k"], rnd["pr_auc"], color=RANDOM, lw=1.6, marker="o", ms=3.5, zorder=2)
    ax.axhline(all_val, color=INK2, lw=1.0, ls=(0, (1, 2)), zorder=2)
    ax.plot(four["k"], four["pr_auc"], color=BLUE, lw=3, zorder=4, solid_capstyle="round", solid_joinstyle="round")
    ax.scatter(four["k"], four["pr_auc"], s=30, color=BLUE, edgecolor="white", linewidth=1.5, zorder=5)

    # one-row legend above the plot (all lines meet at the right edge, so end labels would collide)
    from matplotlib.lines import Line2D
    handles = ([Line2D([], [], color=BLUE, lw=3, marker="o", ms=5, mec="white")]
               + [Line2D([], [], color=COLORS[n], lw=1.6, marker="o", ms=3.5) for n in singles]
               + [Line2D([], [], color=RANDOM, lw=1.6, marker="o", ms=3.5),
                  Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 2)))])
    names = ["Four votes combined"] + singles + ["Random features", f"All {k_all} features ({all_val:.3f})"]
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.065, 0.915), ncol=7, frameon=False,
               fontsize=8.8, handlelength=1.8, columnspacing=1.1, labelcolor=INK2)

    # the two points the question is about
    # labels sit in the empty band above every line (0.070+), right-aligned left of k=30 and left-aligned
    # right of k=45, so they never cross a line or each other
    for k, txt, tx, ha in [(30, "k = 30 (fixed in advance): 0.063", 28.5, "right"),
                           (45, "k = 45: 0.066", 47.5, "left")]:
        v = float(four.loc[four["k"] == k, "pr_auc"].iloc[0])
        ax.scatter(k, v, s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=6)
        ax.annotate(txt, (k, v), xytext=(tx, 0.0735), ha=ha, va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=AXIS_C, lw=0.8, shrinkA=3, shrinkB=5,
                                    connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    ax.set_xticks(ks, [str(k) if k != k_all else f"all {k}" for k in ks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Number of features kept (top k of each ranking, log scale)", fontsize=9.5, color=MUTED)
    ax.set_ylabel("PR-AUC (higher = better ranking of failing drives)", fontsize=9.5, color=MUTED)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_C)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    finish(fig, "Feature selection for SSD failure prediction: four votes combined (WEFR) vs single votes vs random "
                "features", "",
           rep / "figures" / f"wefr_k_{model}.png")



if __name__ == "__main__":
    import sys
    if "--k" in sys.argv:
        plot_k(load_config())
    else:
        main()
