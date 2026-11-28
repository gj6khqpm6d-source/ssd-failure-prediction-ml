"""SHAP analysis of the model's real results (MB1, test months Sep / Oct / Nov 2019).

    python -m src.shap_analysis            (after run.py has saved the monthly models)
    python -m src.shap_analysis --plot     (redraw the charts from the saved SHAP table)

The steps follow the reasoning of Lundberg et al. 2020 ("From local explanations to global understanding
with explainable AI for trees", Nature Machine Intelligence): start from a question about the model, answer
it with many local explanations. Here every question is about what the model actually did:

  1 reach vs strength which factors push failing drives, how often and how hard?  (their point: a summary
                     must separate the size of an effect from how many cases it touches)
  2 outcomes         what separates caught, missed, early-alarm, false-alarm and healthy drives?
  3 groups           failing drives clustered by their SHAP values; size, catch rate and lead time per group
  4 stability        are the reasons the same in the Sep, Oct and Nov models? (their monitoring idea:
                     track explanations over a deployment)

For each test month the SAVED monthly Random Forest is explained (nothing is retrained). One row per drive:
  caught / missed   failing drives (fail within 30 days), on their highest-score day; caught = above that
                    month's ALARM threshold
  early alarm       drives that fail later than 30 days, on their highest-score day above the threshold
  false alarm       drives that never fail in the dataset, on their highest-score day above the threshold
  healthy           1,500 random drive-days of never-failing drives (the reference group)
SHAP values of one SMART attribute's raw, normalised and window features are summed (SHAP is additive).

Outputs (aggregates only, no drive IDs, in reports/week3/):
  shap_reach_strength_MB1.csv, shap_outcomes_MB1.csv, shap_false_alarms_MB1.csv, shap_groups_MB1.csv,
  shap_stability_MB1.csv and four figures. The per-drive table stays local (data/processed/).
"""
import argparse

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import silhouette_score

from src.config import ROOT, load_config
from src.figures import AXIS, BLUE, INK, INK2, MUTED, NEUTRAL_MARK, SMART
from src.shap_plots import finish
from src.train import assign_pools, eval_rows, in_period, period_for_month

MODEL = "MB1"
HEALTHY_SAMPLE = 1500
ACTIVE = 0.05            # a factor "acts" on a drive when it pushes its score up by more than 0.05
ORANGE = "#eb6834"
GROUPS = ["caught", "missed", "early alarm", "false alarm", "healthy"]
DIVERGE = LinearSegmentedColormap.from_list("toward_fail", [BLUE, "#f7f6f2", ORANGE])


def name(a: str) -> str:
    return f"{SMART.get(a, 'SMART ' + a)} ({a})"


def explain_month(t: pd.DataFrame, month: str, cfg: dict, rng) -> pd.DataFrame:
    b = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{MODEL}.joblib")
    feats, pipe, thr = b["features"], b["estimator"], b["alarm_threshold"]
    te = eval_rows(in_period(t, period_for_month(month, cfg)["test"])).reset_index(drop=True)
    te["score"] = pipe.predict_proba(te[feats])[:, 1]
    top = lambda d: d.sort_values("score").groupby("disk_id").tail(1)      # each drive's highest-score day
    fail = top(te[te["label"] == 1])
    fail = fail.assign(group=np.where(fail["score"] > thr, "caught", "missed"))
    # lead time of caught drives: days before failure of the FIRST day above the threshold
    first = te[(te["label"] == 1) & (te["score"] > thr)].sort_values("ds").groupby("disk_id").head(1)
    fail = fail.merge(first[["disk_id", "days_to_failure"]].rename(columns={"days_to_failure": "lead_days"}),
                      on="disk_id", how="left")
    early = top(te[(te["days_to_failure"] > cfg["label"]["horizon_days"]) & (te["score"] > thr)])
    never = te[te["days_to_failure"].isna()]
    false = top(never[never["score"] > thr])
    healthy = never.iloc[rng.choice(len(never), min(HEALTHY_SAMPLE, len(never)), replace=False)]
    rows = pd.concat([fail, early.assign(group="early alarm"), false.assign(group="false alarm"),
                      healthy.assign(group="healthy")], ignore_index=True)
    X = pd.DataFrame(pipe[:-1].transform(rows[feats]), columns=feats)
    sv = shap.TreeExplainer(pipe[-1]).shap_values(X.to_numpy(), check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    by_attr = pd.DataFrame(sv, columns=feats).T.groupby(lambda f: f.split("_")[1]).sum().T
    by_attr.columns = [f"smart_{c}" for c in by_attr.columns]
    raw = rows[[c for c in ("r_183", "r_5", "r_180") if c in rows]].add_prefix("reading_")
    meta = rows[["disk_id", "ds", "group", "score", "days_to_failure", "lead_days"]].assign(month=month, threshold=thr)
    print(f"  {month}: " + ", ".join(f"{g} {int((rows['group'] == g).sum())}" for g in GROUPS), flush=True)
    return pd.concat([meta.reset_index(drop=True), raw.reset_index(drop=True), by_attr.reset_index(drop=True)], axis=1)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)


def table_heatmap(ax, m: pd.DataFrame, fmt="{:+.2f}", vmax=None):
    """Annotated diverging heatmap: orange = pushes toward fail, blue = toward healthy, numbers in ink."""
    v = vmax or float(np.nanmax(np.abs(m.to_numpy())))
    ax.imshow(m.to_numpy(), cmap=DIVERGE, vmin=-v, vmax=v, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            x = m.iat[i, j]
            ax.text(j, i, fmt.format(x), ha="center", va="center", fontsize=9.5,
                    color="white" if abs(x) > 0.6 * v else INK)
    ax.set_xticks(range(m.shape[1]), m.columns, fontsize=9.5, color=INK2)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=9.5, color=INK2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def analyse(d: pd.DataFrame, cfg: dict) -> None:
    rep = ROOT / cfg["paths"]["reports"] / "week3"
    fig_dir = rep / "figures"
    attrs = [c for c in d.columns if c.startswith("smart_")]
    ids = [a.split("_")[1] for a in attrs]
    fail = d[d["group"].isin(["caught", "missed"])]

    # 1 reach vs strength: how many failing drives each factor acts on, and how hard
    act = fail[attrs] > ACTIVE
    r1 = pd.DataFrame({"factor": [name(i) for i in ids], "share_of_failing_drives": act.mean().to_numpy(),
                       "median_push_when_acting": [fail.loc[act[a], a].median() if act[a].any() else 0 for a in attrs],
                       "share_of_caught": (d.loc[d["group"] == "caught", attrs] > ACTIVE).mean().to_numpy(),
                       "share_of_missed": (d.loc[d["group"] == "missed", attrs] > ACTIVE).mean().to_numpy()})
    r1 = r1.sort_values("share_of_failing_drives", ascending=False)
    r1.round(3).to_csv(rep / f"shap_reach_strength_{MODEL}.csv", index=False)
    # On MB1 SMART 183, 5 and 180 act on exactly the same drives (one bad-block event moves all three), so the
    # chart shows them as one point: the sum of their pushes (SHAP is additive).
    fam = [a for a in ("smart_183", "smart_5", "smart_180") if a in attrs]
    sig = fail[fam].sum(axis=1)
    pts = [("Bad-block signal\n(SMART 183 + 5 + 180)", float((sig > ACTIVE).mean()), float(sig[sig > ACTIVE].median()))]
    pts += [(r["factor"], r["share_of_failing_drives"], r["median_push_when_acting"]) for _, r in r1.iterrows()
            if r["share_of_failing_drives"] > 0.02 and not any(r["factor"].endswith(f"({a.split('_')[1]})") for a in fam)]
    offset = {"Data written (241)": (0, 14), "Wear-range delta (177)": (0, -16), "Power-on hours (9)": (10, 0)}
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.12)
    for lab, x, y in pts:
        big = lab.startswith("Bad-block")
        ax.scatter(x, y, s=110 if big else 80, color=BLUE if big else NEUTRAL_MARK, edgecolor="white",
                   linewidth=1.5, zorder=3)
        dx, dy = offset.get(lab, (10, 0))
        ax.annotate(f"{lab}: {x:.0%} of drives, push {y:+.2f}" if big else lab, (x, y), xytext=(dx, dy),
                    textcoords="offset points", va="center", ha="left" if dx else "center", fontsize=9.5,
                    color=INK if big else INK2, fontweight="semibold" if big else "normal")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, max(p[2] for p in pts) * 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(f"Share of the {len(fail)} failing drives it acts on (pushes the score up by more than {ACTIVE})",
                  fontsize=10, color=INK2)
    ax.set_ylabel("Typical push when it acts (median SHAP value)", fontsize=10, color=INK2)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    finish(fig, f"SHAP on {MODEL} failing drives: one decisive signal (bad blocks) vs several weak ones", "",
           fig_dir / f"shap_reach_strength_{MODEL}.png")

    # 2 outcomes: mean push per factor in each outcome group, plus the score
    top_f = r1["factor"].head(8).tolist()
    col = {name(i): a for i, a in zip(ids, attrs)}
    n = d["group"].value_counts()
    m = pd.DataFrame({f"{g}\n(n = {n.get(g, 0):,})": [d.loc[d["group"] == g, col[f]].mean() for f in top_f]
                      for g in GROUPS}, index=top_f)
    m.loc["Fail score (model output)"] = [d.loc[d["group"] == g, "score"].mean() for g in GROUPS]
    m.round(4).to_csv(rep / f"shap_outcomes_{MODEL}.csv")
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.80, bottom=0.04)
    table_heatmap(ax, m.iloc[:-1])
    ax.set_ylim(len(m) - 0.5, -0.5)
    for j, v in enumerate(m.iloc[-1]):                       # score row: plain numbers, not coloured
        ax.text(j, len(m) - 1, f"{v:.2f}", ha="center", va="center", fontsize=10, fontweight="semibold", color=INK)
    ax.set_yticks(range(len(m)), m.index, fontsize=9.5, color=INK2)
    ax.axhline(len(m) - 1.5, color=AXIS, lw=1)
    finish(fig, f"SHAP by model outcome for {MODEL}: mean push of each factor (orange = toward fail, blue = toward healthy)",
           "", fig_dir / f"shap_outcomes_{MODEL}.png")

    # the false alarms one by one (no drive IDs in the committed table)
    fa = d[d["group"] == "false alarm"].copy()
    if len(fa):
        ranked = [s.sort_values(ascending=False) for _, s in fa[attrs].iterrows()]
        out = fa[["month", "score", "threshold"] + [c for c in fa.columns if c.startswith("reading_")]].copy()
        for k in range(3):
            out[f"factor_{k + 1}"] = [name(s.index[k].split("_")[1]) for s in ranked]
            out[f"push_{k + 1}"] = [s.iloc[k] for s in ranked]
        out.round(3).to_csv(rep / f"shap_false_alarms_{MODEL}.csv", index=False)

    # 3 groups of failing drives: hierarchical clustering of SHAP vectors, k by silhouette
    Xf = fail[attrs].to_numpy()
    Z = linkage(Xf, method="ward")
    ks = {k: silhouette_score(Xf, fcluster(Z, k, "maxclust")) for k in range(2, 6)}
    k = max(ks, key=ks.get)
    lab = fcluster(Z, k, "maxclust")
    rows = []
    for c in np.unique(lab):
        g = fail[lab == c]
        mean = g[attrs].mean()
        rows.append({"group": int(c), "drives": len(g), "share": len(g) / len(fail),
                     "caught": float((g["group"] == "caught").mean()),
                     "median_lead_days_caught": g["lead_days"].median(),
                     "mean_score": g["score"].mean(),
                     "top_factors": ", ".join(f"{name(a.split('_')[1])} {mean[a]:+.2f}"
                                              for a in mean.sort_values(ascending=False).index[:3])})
    r3 = pd.DataFrame(rows).sort_values("drives", ascending=False)
    r3.round(3).to_csv(rep / f"shap_groups_{MODEL}.csv", index=False)
    print("silhouette by k:", {k_: round(v, 3) for k_, v in ks.items()}, "-> k =", k)

    # 4 stability: mean push on caught drives, per monthly model
    caught = d[d["group"] == "caught"]
    months = sorted(d["month"].unique())
    s = pd.DataFrame({f"{mo} model\n(caught {int((caught['month'] == mo).sum())})":
                      [caught.loc[caught["month"] == mo, col[f]].mean() for f in top_f] for mo in months}, index=top_f)
    s.round(4).to_csv(rep / f"shap_stability_{MODEL}.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fig.subplots_adjust(left=0.36, right=0.98, top=0.80, bottom=0.03)
    table_heatmap(ax, s, vmax=float(np.abs(m.iloc[:-1].to_numpy()).max()))
    finish(fig, f"SHAP stability for {MODEL}: why caught drives were caught, per monthly model", "",
           fig_dir / f"shap_stability_{MODEL}.png")

    print(r1.head(8).round(3).to_string(index=False))
    print(m.round(3).to_string())
    print(r3.round(2).to_string(index=False))
    print(s.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redo the analysis from the saved SHAP table")
    args = ap.parse_args()
    cfg = load_config()
    path = ROOT / cfg["paths"]["processed"] / f"shap_outcomes_{MODEL}.parquet"     # local: has drive IDs
    if not args.plot:
        rng = np.random.default_rng(cfg["seed"])
        t = assign_pools(pd.read_parquet(ROOT / cfg["paths"]["processed"] / f"features_{MODEL}.parquet"), cfg)
        d = pd.concat([explain_month(t, mo, cfg, rng) for mo in cfg["split"]["test_months"]], ignore_index=True)
        d = d.fillna({c: 0.0 for c in d.columns if c.startswith("smart_")})   # factor unused by a month's model = 0
        d.to_parquet(path, index=False)
    analyse(pd.read_parquet(path), cfg)


if __name__ == "__main__":
    main()
