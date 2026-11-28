"""Standard SHAP charts for the questions of src.shap_analysis (MB1, Sep / Oct / Nov 2019 test months).

    python -m src.shap_charts          (after python -m src.shap_analysis has saved the SHAP table)

Each chart answers one question about what the model did, with the plot type the shap library and
Lundberg et al. 2020 use for it:
  Q1  beeswarm        which factors push failing drives, how often and how hard (dot = one failing drive)
  Q2  cohort bar      how the factors differ between caught, missed, false-alarm and healthy drives
  Q2  decision plot   how each November drive's score is built up, factor by factor, to above or below the alarm
  Q2  waterfalls      one caught, one missed and one false-alarm drive, side by side
  Q4  cohort bar      why caught drives were caught, in each monthly model
(Q3, the clustering heatmap, is drawn by src.shap_plots.)
Factors are SMART attributes: the SHAP values of each attribute's raw, normalised and window features
summed (SHAP is additive); dot colour is the attribute's reading that day.
"""
import io

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT, load_config
from src.figures import AXIS, BLUE, INK, INK2, MUTED

ORANGE, MAGENTA, AQUA, YELLOW, GRAY = "#eb6834", "#e87ba4", "#1baf7a", "#eda100", "#9b9a94"   # dataviz palette
from src.shap_analysis import MODEL, name
from src.shap_plots import finish

COHORTS = {"caught": "Caught failing drives", "missed": "Missed failing drives",
           "false alarm": "False alarms", "healthy": "Healthy drives"}


def explanation(d: pd.DataFrame) -> shap.Explanation:
    ids = [c.split("_")[1] for c in d.columns if c.startswith("smart_")]
    return shap.Explanation(values=d[[f"smart_{a}" for a in ids]].to_numpy(float),
                            base_values=d["base_value"].to_numpy(float),
                            data=d[[f"reading_{a}" for a in ids]].to_numpy(float),
                            feature_names=[name(a) for a in ids])


def save(title: str, out, fig=None) -> None:
    fig = fig or plt.gcf()
    finish(fig, title, "", out)


def grouped_bars(e: shap.Explanation, labels: np.ndarray, order: list[str], colors: list[str], xlabel: str):
    """Mean SHAP per factor for each cohort, side by side (signed: right = toward fail, left = toward
    healthy). Replaces shap.plots.bar(cohorts), which draws every cohort in the same red with hatching."""
    k = 8
    rank = np.argsort(-np.abs(e[labels == order[0]].values).mean(0))[:k]      # factors by the first cohort
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.10)
    h = 0.8 / len(order)
    for c_i, (lab, col) in enumerate(zip(order, colors)):
        v = e[labels == lab].values[:, rank].mean(0)
        y = np.arange(k) + (c_i - (len(order) - 1) / 2) * h
        ax.barh(y, v, height=h * 0.92, color=col, label=lab, zorder=3)
    ax.set_yticks(np.arange(k), [e.feature_names[i] for i in rank], fontsize=10, color=INK2)
    ax.set_ylim(k - 0.5, -0.5)
    ax.axvline(0, color=AXIS, lw=1, zorder=4)
    ax.grid(axis="x", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    ax.tick_params(axis="y", labelsize=10, colors=INK)
    ax.set_xlabel(xlabel, fontsize=10, color=INK2)
    fig.legend(loc="upper left", bbox_to_anchor=(0.27, 0.93), ncol=len(order), frameon=False, fontsize=9.5,
               labelcolor=INK2, handlelength=1.2, columnspacing=1.4)
    return fig


def waterfall_png(e: shap.Explanation, title: str) -> np.ndarray:
    shap.plots.waterfall(e, max_display=7, show=False)
    fig = plt.gcf()
    fig.set_size_inches(5.6, 4.4)
    fig.axes[0].set_title(title, loc="left", fontsize=12, color=INK, pad=28)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    buf.seek(0)
    return plt.imread(buf)


def main():
    cfg = load_config()
    d = pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"shap_outcomes_{MODEL}.parquet")
    d = d.fillna({c: 0.0 for c in d.columns if c.startswith(("smart_", "reading_"))})
    out = ROOT / cfg["paths"]["reports"] / "week3" / "figures"
    e = explanation(d)
    grp = d["group"].to_numpy()

    # Q1: beeswarm of the failing drives only
    fail = np.isin(grp, ["caught", "missed"])
    shap.plots.beeswarm(e[fail], max_display=8, show=False, plot_size=(10, 5.6))
    save(f"Q1  What drives the fail score of {MODEL}'s {fail.sum()} failing drives?", out / f"shap_q1_beeswarm_{MODEL}.png")

    # Q2: cohort bar by outcome (mean |SHAP|)
    keep = np.isin(grp, list(COHORTS))
    lab = {g: f"{COHORTS[g]} ({(grp == g).sum():,})" for g in COHORTS}
    labels = np.array([lab[g] for g in grp[keep]])
    fig = grouped_bars(e[keep], labels, list(lab.values()), [BLUE, ORANGE, MAGENTA, GRAY],
                       "Mean SHAP value: push on the fail score (right = toward fail, left = toward healthy)")
    save(f"Q2  Which factors separate the model's outcomes? ({MODEL}, Sep-Nov 2019)",
         out / f"shap_q2_outcomes_{MODEL}.png", fig)

    # Q2: decision plot for the November model (one base value): caught, missed, false alarms
    nov = (d["month"] == d["month"].max()).to_numpy()
    sel = nov & np.isin(grp, ["caught", "missed", "false alarm"])
    en = e[sel]
    thr = float(d.loc[nov, "threshold"].iloc[0])
    fa = np.where(grp[sel] == "false alarm")[0]
    shap.decision_plot(float(en.base_values[0]), en.values, features=en.data, feature_names=en.feature_names,
                       feature_display_range=slice(None, -9, -1), highlight=fa, show=False, auto_size_plot=False,
                       xlim=(0, 1))
    fig = plt.gcf()
    fig.set_size_inches(10, 6.6)
    ax = fig.axes[0]
    ax.axvline(thr, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(thr + 0.01, ax.get_ylim()[0] + 0.3, f"alarm threshold {thr:.2f}", va="bottom", ha="left",
            fontsize=9.5, color=INK)
    ax.set_xlabel("Fail score (model output), built up factor by factor from the average drive (bottom)",
                  fontsize=10)
    save(f"Q2  How the November model scores {sel.sum() - len(fa)} failing drives and {len(fa)} false alarms "
         f"(dashed)", out / f"shap_q2_decision_{MODEL}.png", fig)

    # Q2: three single drives, November: a caught drive, a typical missed drive, a false alarm with bad blocks
    dn = d[nov].reset_index(drop=True)
    en_all = e[nov]
    pick = {}
    c = dn.index[(dn["group"] == "caught") & (dn["disk_id"] == 1991)]
    pick["caught"] = c[0] if len(c) else dn.index[dn["group"] == "caught"][0]
    m = dn[dn["group"] == "missed"]
    pick["missed"] = (m["score"] - m["score"].median()).abs().idxmin()
    f = dn[(dn["group"] == "false alarm")].sort_values("score")
    pick["false alarm"] = f.index[-1]
    titles = {"caught": "Caught: failed the next day", "missed": "Missed: a typical failing drive",
              "false alarm": "False alarm: never failed in the data"}
    imgs = [waterfall_png(en_all[int(i)], f"{titles[k]}  (score {dn.loc[i, 'score']:.2f})") for k, i in pick.items()]
    h = max(i.shape[0] for i in imgs)
    imgs = [np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)), constant_values=1.0) for i in imgs]
    fig = plt.figure(figsize=(21, 21 * h / sum(i.shape[1] for i in imgs) + 0.6))
    ax = fig.add_axes([0, 0, 1, 0.92])
    ax.imshow(np.concatenate(imgs, axis=1))
    ax.axis("off")
    save(f"Q2  Three November drives explained: from the average score E[f(X)] to the drive's own score f(x) "
         f"(alarm threshold {thr:.2f})", out / f"shap_q2_waterfalls_{MODEL}.png", fig)

    # Q4: cohort bar by monthly model, caught drives only
    cg = grp == "caught"
    months = sorted(d["month"].unique())
    ml = {mo: f"{mo} model ({(d.loc[cg, 'month'] == mo).sum()} caught)" for mo in months}
    mlab = np.array([ml[mo] for mo in d.loc[cg, "month"]])
    fig = grouped_bars(e[cg], mlab, list(ml.values()), [BLUE, AQUA, YELLOW][: len(months)],
                       "Mean SHAP value on caught drives: push on the fail score")
    save(f"Q4  Are the reasons stable? Why caught drives were caught, per monthly model ({MODEL})",
         out / f"shap_q4_stability_{MODEL}.png", fig)


if __name__ == "__main__":
    main()
