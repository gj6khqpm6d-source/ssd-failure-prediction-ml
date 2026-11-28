"""SHAP charts for the questions of src.shap_analysis (MB1, Sep / Oct / Nov 2019 test months).

    python -m src.shap_charts          (after python -m src.shap_analysis has saved the SHAP table)

Drawn with the shap library's own plots in its own style (white background, default font, shap red / blue,
group sizes in brackets), as in the shap documentation and Lundberg et al. 2020; scatter charts, no bars:
  Q1  beeswarm        which factors push failing drives, how often and how hard (dot = one failing drive)
  Q1  scatter x 2     dependence plots for the selected continuous factors (see the variable selection below)
  Q2  scatter         local explanation embedding: each drive placed by the SHAP of its bad-block signal and of
                      its wear / workload factors, marked by outcome (caught, missed, false alarm, healthy)
  Q2  decision plot   how each November drive's score is built up, factor by factor, to above or below the alarm
(Q3, the clustering heatmap, is drawn by src.shap_plots.)
Factors are SMART attributes: the SHAP values of each attribute's raw, normalised and window features
summed (SHAP is additive); the feature value is the attribute's reading that day.
"""
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT, load_config
from src.shap_analysis import MODEL, name

# Variable selection for the scatter charts (numbers from the explained drives, Sep-Nov 2019):
#   Runtime bad blocks (183) and reallocated sectors (5): identical on MB1 (Spearman 1.00) and 0 on 96% of
#     drives, so a dependence scatter is two blobs; their effect is shown in the Q2 embedding instead, summed
#     with unused reserved blocks (180), which moves with them when a block is retired.
#   Data written (241) and wear-range delta (177): Spearman 0.95 (wear follows writes), so plot one: data
#     written, the more important of the two (mean |SHAP| on failing drives 0.034 vs 0.031).
#   Power-on hours (9): continuous (3,767 distinct readings), weakly related to the others (Spearman <= 0.39).
#   Colour of each dependence scatter: shap's interaction heuristic (shap.utils.approximate_interactions),
#     restricted to factors that matter (mean |SHAP| >= 0.01 on failing drives); unrestricted it picks power
#     cycles for power-on hours, a factor with almost no effect (0.004).
DEPENDENCE = ["9", "241"]
COLOUR_CANDIDATES = ["180", "9", "177", "241", "242"]
BAD_BLOCK = ["183", "5", "180"]
WEAR_WORKLOAD = ["9", "177", "241", "242"]


def explanation(d: pd.DataFrame) -> shap.Explanation:
    ids = [c.split("_")[1] for c in d.columns if c.startswith("smart_")]
    return shap.Explanation(values=d[[f"smart_{a}" for a in ids]].to_numpy(float),
                            base_values=d["base_value"].to_numpy(float),
                            data=d[[f"reading_{a}" for a in ids]].to_numpy(float),
                            feature_names=[name(a) for a in ids])


def save(title: str, out) -> None:
    """Plain title in the default font, as in the shap examples; white background."""
    fig = plt.gcf()
    fig.suptitle(title, fontsize=13, y=1.0)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    plt.rcdefaults()                     # undo the project chart style: these follow shap's own look
    cfg = load_config()
    d = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"shap_outcomes_{MODEL}.parquet")
    d = d.fillna({c: 0.0 for c in d.columns if c.startswith(("smart_", "reading_"))})
    out = ROOT / cfg["paths"]["reports"] / "week3" / "figures"
    e = explanation(d)
    grp = d["group"].to_numpy()

    # Q1: beeswarm of the failing drives
    fail = np.isin(grp, ["caught", "missed"])
    shap.plots.beeswarm(e[fail], max_display=8, show=False, plot_size=(9, 5.2))
    save(f"Q1  What drives the fail score of {MODEL}'s {fail.sum()} failing drives?", out / f"shap_q1_beeswarm_{MODEL}.png")

    # Q1: dependence scatters for the selected continuous factors (see VARIABLES)
    fig, axes = plt.subplots(1, len(DEPENDENCE), figsize=(7 * len(DEPENDENCE), 5))
    for ax, a in zip(axes, DEPENDENCE):
        j = e.feature_names.index(name(a))
        allowed = {e.feature_names.index(name(c)) for c in COLOUR_CANDIDATES if c != a}
        c_j = next(int(i) for i in shap.utils.approximate_interactions(j, e.values, e.data) if int(i) in allowed)
        shap.plots.scatter(e[:, j], color=e[:, c_j], ax=ax, show=False, dot_size=10, alpha=0.7)
        lo, hi = np.nanpercentile(e.data[:, j], [0.5, 99.5])
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    fig.subplots_adjust(wspace=0.45)
    save(f"Q1  How the two main continuous factors push the score ({MODEL}, one dot per drive)",
         out / f"shap_q1_dependence_{MODEL}.png")

    # Q2: local explanation embedding (Lundberg et al. Fig 6): every drive placed by its two SHAP families
    fam_x = [f"smart_{a}" for a in BAD_BLOCK if f"smart_{a}" in d]
    fam_y = [f"smart_{a}" for a in WEAR_WORKLOAD if f"smart_{a}" in d]
    x, y = d[fam_x].sum(axis=1).to_numpy(), d[fam_y].sum(axis=1).to_numpy()
    red, blue = shap.plots.colors.red_rgb, shap.plots.colors.blue_rgb
    style = [("healthy", "Healthy drives", dict(color="#bbbbbb", s=8, alpha=0.5)),
             ("missed", "Missed failing drives", dict(color=blue, s=14, alpha=0.7)),
             ("caught", "Caught failing drives", dict(color=red, s=14, alpha=0.7)),
             ("early alarm", "Early alarms (failed 36-46 days later)", dict(color="black", s=60, marker="^")),
             ("false alarm", "False alarms", dict(color="black", s=70, marker="x", linewidths=2))]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for g, lab, kw in style:
        k = grp == g
        ax.scatter(x[k], y[k], label=f"{lab} [{k.sum():,}]", zorder=3 if g in ("early alarm", "false alarm") else 2, **kw)
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.axvline(0, color="#999999", lw=0.8, zorder=1)
    ax.set_xlabel("SHAP of the bad-block signal (SMART 183 + 5 + 180)")
    ax.set_ylabel("SHAP of wear and workload (SMART 9 + 177 + 241 + 242)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    save(f"Q2  Every explained drive placed by its two SHAP factor families ({MODEL}, Sep-Nov 2019)",
         out / f"shap_q2_embedding_{MODEL}.png")

    # Q2: decision plot of the November model (one base value): failing drives and false alarms
    nov = (d["month"] == d["month"].max()).to_numpy()
    sel = nov & np.isin(grp, ["caught", "missed", "false alarm"])
    en = e[sel]
    thr = float(d.loc[nov, "threshold"].iloc[0])
    fa = np.where(grp[sel] == "false alarm")[0]
    shap.decision_plot(float(en.base_values[0]), en.values, features=en.data, feature_names=en.feature_names,
                       feature_display_range=slice(None, -9, -1), highlight=fa, show=False, xlim=(0, 1))
    ax = plt.gca()
    ax.axvline(thr, color="#333333", lw=1, ls="--")
    ax.text(thr + 0.01, ax.get_ylim()[0] + 0.3, f"alarm threshold {thr:.2f}", fontsize=11, color="#333333")
    save(f"Q2  November model: {sel.sum() - len(fa)} failing drives and {len(fa)} false alarms (dashed)",
         out / f"shap_q2_decision_{MODEL}.png")


if __name__ == "__main__":
    main()
