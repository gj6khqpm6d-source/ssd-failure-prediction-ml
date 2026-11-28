"""SHAP charts for the questions of src.shap_analysis (MB1, Sep / Oct / Nov 2019 test months).

    python -m src.shap_charts          (after python -m src.shap_analysis has saved the SHAP table)

Drawn with the shap library's own plots in its own style (white background, default font, shap red / blue,
cohort bars hatched with the count in brackets), as in the shap documentation and Lundberg et al. 2020:
  Q1  beeswarm        which factors push failing drives, how often and how hard (dot = one failing drive)
  Q2  cohort bar      how the factors differ between caught, missed, false-alarm and healthy drives
  Q2  decision plot   how each November drive's score is built up, factor by factor, to above or below the alarm
  Q2  waterfall x 3   one caught, one missed and one false-alarm drive (November model)
  Q4  cohort bar      why caught drives were caught, in each monthly model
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

COHORTS = {"caught": "Caught failing drives", "missed": "Missed failing drives",
           "false alarm": "False alarms", "healthy": "Healthy drives"}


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

    # Q2: cohort bar by outcome (mean |SHAP|), shap's cohort format
    keep = np.isin(grp, list(COHORTS))
    labels = np.array([COHORTS[g] for g in grp[keep]])
    shap.plots.bar(e[keep].cohorts(labels).abs.mean(0), max_display=8, show=False)
    plt.gcf().set_size_inches(9, 7)
    save(f"Q2  Which factors separate the model's outcomes? ({MODEL}, Sep-Nov 2019)", out / f"shap_q2_outcomes_{MODEL}.png")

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

    # Q2: three single drives, November: caught (drive 1991), a typical missed drive, a false alarm with bad blocks
    dn = d[nov].reset_index(drop=True)
    e_nov = e[nov]
    c = dn.index[(dn["group"] == "caught") & (dn["disk_id"] == 1991)]
    m = dn[dn["group"] == "missed"]
    pick = {"caught": c[0] if len(c) else dn.index[dn["group"] == "caught"][0],
            "missed": (m["score"] - m["score"].median()).abs().idxmin(),
            "false_alarm": dn[dn["group"] == "false alarm"].sort_values("score").index[-1]}
    titles = {"caught": "Caught: failed the next day", "missed": "Missed: a typical failing drive",
              "false_alarm": "False alarm: never failed in the data"}
    for k, i in pick.items():
        shap.plots.waterfall(e_nov[int(i)], max_display=7, show=False)
        save(f"Q2  {titles[k]}", out / f"shap_q2_waterfall_{k}_{MODEL}.png")

    # Q4: cohort bar by monthly model, caught drives only
    cg = grp == "caught"
    mlab = np.array([f"{mo} model" for mo in d.loc[cg, "month"]])
    shap.plots.bar(e[cg].cohorts(mlab).abs.mean(0), max_display=8, show=False)
    plt.gcf().set_size_inches(9, 7)
    save(f"Q4  Why caught drives were caught, per monthly model ({MODEL})", out / f"shap_q4_stability_{MODEL}.png")


if __name__ == "__main__":
    main()
