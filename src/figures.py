"""README figures in one consistent style.   python -m src.figures

Every figure is drawn from results already saved by the pipeline - nothing here trains a model:
  shap_drive_MB1_1991.png        SHAP split of one alarmed drive's score   (saved Nov-2019 model, see figure_drive_shap.py)
  wefr_ablation_MB1.png          four-vote feature selection vs alternatives (reports/week2/experiment_wefr.csv)
  failure_modes_MC1_shap.png     mean SHAP per failure mode                 (reports/week3/failure_modes_MC1_mean_shap.csv)
  failure_modes_MC1_timeline.png failures per month by mode                 (reports/week3/failure_modes_MC1_monthly.csv)
  smart_visibility.png           share of drives whose error counters moved (reports/week2/smart_visibility.csv)
  leadtime_MB1.png               warning time and score run-up              (data/processed/test_scores_MB1.parquet)

Style: one palette (validated categorical slots, blue <-> red diverging pair with a gray midpoint), hairline
solid gridlines, rounded data-ends on bars, values labelled selectively, text never in a series color.
"""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

from src.config import ROOT, load_config

# ---------------------------------------------------------------- palette (reference instance, light mode)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical slots 1-4
RED, NEUTRAL = "#e34948", "#f0efec"                                       # diverging pole, midpoint
NEUTRAL_MARK = "#c3c2b7"                                                  # "no signal" / de-emphasis
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#184f95", "#6da7ec", NEUTRAL, "#f08f8e", "#b52f2f"])

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 8, "axes.titlepad": 10,
})
DPI = 200

SMART = {"1": "Read error rate", "5": "Reallocated sectors", "9": "Power-on hours", "12": "Power cycles",
         "170": "Reserved blocks available", "171": "Program fails", "172": "Erase fails",
         "173": "Erase count (wear)", "174": "Unexpected power loss", "175": "Power-loss protection",
         "177": "Wear-range delta", "180": "Unused reserved blocks", "181": "Program fails (total)",
         "182": "Erase fails (total)", "183": "Runtime bad blocks", "184": "End-to-end errors",
         "187": "Uncorrectable errors", "190": "Airflow temperature", "194": "Temperature", "195": "ECC recovered", "196": "Reallocation events",
         "197": "Pending sectors", "198": "Offline uncorrectable", "199": "CRC errors", "241": "Data written",
         "242": "Data read"}
SUFFIX = {"d1": "1-day change", "d7": "7-day change", "d30": "30-day change", "max7": "7-day largest jump"}


def feature_label(f: str) -> str:
    """r_183_d30 -> 'Runtime bad blocks · 30-day change'; n_5 -> 'Reallocated sectors (normalised)'."""
    kind, sid, *rest = f.split("_")
    name = SMART.get(sid, f"SMART {sid}")
    if rest:
        return f"{name} · {SUFFIX.get(rest[0], rest[0])}"
    return name + (" (normalised)" if kind == "n" else "")


# ---------------------------------------------------------------- shared pieces
def new_fig(w: float, h: float, left: float, right: float, top: float, bottom: float):
    """Fixed margins (inches) instead of tight_layout, so pixel-based rounding stays exact."""
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    ax = fig.add_axes([left / w, bottom / h, 1 - (left + right) / w, 1 - (top + bottom) / h])
    return fig, ax


def header(fig, title: str, subtitle: str, h: float, x: float = 0.25):
    fig.text(x / fig.get_figwidth(), 1 - 0.28 / h, title, fontsize=13.5, fontweight="semibold", color=INK, va="top")
    fig.text(x / fig.get_figwidth(), 1 - 0.62 / h, subtitle, fontsize=10, color=INK2, va="top", linespacing=1.45)


def footer(fig, text: str, h: float, x: float = 0.25):
    fig.text(x / fig.get_figwidth(), 0.14 / h, text, fontsize=8, color=MUTED, va="bottom")


def quiet_axes(ax, grid_axis: str = "x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rounded_hbar(ax, y: float, x0: float, w: float, height: float, color: str, r_px: float = 4.0):
    """Horizontal bar from x0 to x0 + w as ONE shape: rounded at the data end (x0 + w), square at x0."""
    if w == 0:
        return
    bbox = ax.get_window_extent()
    dx = (ax.get_xlim()[1] - ax.get_xlim()[0]) / bbox.width          # data units per pixel
    dy = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / bbox.height
    k = r_px * ax.figure.dpi / 100                                    # 4 px at 100 dpi, scaled to output
    rx, ry = min(k * dx, abs(w) / 2), min(k * dy, height / 2)
    sign, end = np.sign(w), x0 + w
    cx = end - sign * rx
    t1, t2 = np.linspace(-np.pi / 2, 0, 9), np.linspace(0, np.pi / 2, 9)
    lo, hi = y - height / 2, y + height / 2
    pts = ([(x0, lo)] + [(cx + sign * rx * np.cos(t), lo + ry + ry * np.sin(t)) for t in t1]
           + [(cx + sign * rx * np.cos(t), hi - ry + ry * np.sin(t)) for t in t2] + [(x0, hi)])
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=3))


def compact(v: float) -> str:
    """1.08e12 -> '1.1T'; small numbers stay as they are."""
    for div, suf in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e4, "K")]:
        if abs(v) >= div:
            return f"{v / div:.1f}{suf}" if div != 1e4 else f"{v / 1e3:.0f}K"
    return f"{v:g}"

def bar_height_px(ax, px: float) -> float:
    """A bar thickness of `px` pixels (at 100 dpi) in y data units, so bars never fill their slot."""
    bbox = ax.get_window_extent()
    return px * ax.figure.dpi / 100 * abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / bbox.height


def save(fig, out):
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- 1. one drive's SHAP split
def fig_shap_drive(out, model="MB1", month="2019-11", disk=1991, day="2019-11-14", cfg=None):
    import joblib
    from src.figure_drive_shap import drive_shap
    sv, vals, base, score = drive_shap(model, month, disk, day, cfg)
    alarm = joblib.load(ROOT / cfg["paths"]["models"] / month / f"{model}.joblib")["alarm_threshold"]
    # SHAP is additive, so a SMART attribute's raw, normalised and window features can be summed
    attr = sv.groupby(sv.index.str.split("_").str[1]).sum().sort_values(key=abs, ascending=False)
    top = attr.index[:5]
    rows = [(SMART.get(a, f"SMART {a}"), a, attr[a]) for a in top]
    rows.append((f"{len(attr) - len(top)} other SMART attributes", None, attr.drop(top).sum()))

    def detail(a):
        now, d30 = vals.get(f"r_{a}"), vals.get(f"r_{a}_d30")
        bits = []
        if now is not None and np.isfinite(now):
            bits.append(f"now {compact(now)}")
        if d30 is not None and np.isfinite(d30) and d30 != 0:
            bits.append(("+" if d30 > 0 else "-") + f"{compact(abs(d30))} in 30 days")
        return f"SMART {a}" + (" · " + ", ".join(bits) if bits else "")

    n = len(rows)
    w, h = 10.0, 1.35 + 0.55 * (n + 0.5) + 0.8
    fig, ax = new_fig(w, h, left=3.0, right=0.6, top=1.35, bottom=0.8)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(n - 0.4, -1.0)
    quiet_axes(ax)
    bh = bar_height_px(ax, 22)
    x = base
    for i, (name, a, c) in enumerate(rows):
        rounded_hbar(ax, i, x, c, bh, RED if c > 0 else BLUE)
        if max(x, x + c) > score - 0.1:                  # near the final line: label before the bar instead
            ax.text(min(x, x + c) - 0.012, i, f"{c:+.2f}", va="center", ha="right", fontsize=9.5, color=INK)
        else:
            ax.text(max(x, x + c) + 0.012, i, f"{c:+.2f}", va="center", fontsize=9.5, color=INK)
        if i < n - 1:
            ax.plot([x + c, x + c], [i + bh / 2, i + 1 - bh / 2], color=AXIS, lw=0.8, zorder=2)
        ax.text(-0.02, i - 0.12, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=INK)
        if a:
            ax.text(-0.02, i + 0.2, detail(a), transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.5, color=MUTED)
        x += c
    ax.set_yticks([])
    # start, end and the alarm threshold as reference lines with labels above the plot
    for xv, lab, col, wt in [(base, f"Average drive\n{base:.2f}", INK2, "normal"),
                             (alarm, f"ALARM threshold\n{alarm:.2f}", MUTED, "normal"),
                             (score, f"Drive {disk}\n{score:.2f}", INK, "semibold")]:
        ax.plot([xv, xv], [-0.5, n - 0.4], color=col if col != MUTED else AXIS, lw=1.0, zorder=1)
        ax.text(xv, -0.6, lab, ha="center", va="bottom", fontsize=9, color=col, fontweight=wt, linespacing=1.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel("Fail score", fontsize=9, color=MUTED)
    header(fig, f"Why drive {disk} was flagged: its fail score, split into SMART factors",
           f"{model}, {pd.Timestamp(day):%d %b %Y}. The drive failed the next day. Red pushes toward \"will fail\";"
           f" the parts add up exactly\nto the model's score ({base:.2f} average + {sv.sum():.2f} = {score:.2f}).", h)
    footer(fig, "SHAP (TreeExplainer) on the saved November 2019 Random Forest; raw, normalised and trend features "
                "of one SMART attribute summed.", h)
    save(fig, out)


# ---------------------------------------------------------------- 2. WEFR ablation
def fig_wefr_ablation(out, cfg):
    r = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr.csv")
    r = r[(r["drive_model"] == "MB1") & (r["threshold_rule"] == "best F0.5")]
    names = {"all features": "All 111 features (no selection)", "WEFR top 30": "Four votes combined (WEFR), top 30",
             "XGBoost gain only": "XGBoost gain only, top 30", "RF importance only": "RF importance only, top 30",
             "Pearson only": "Pearson only, top 30", "Spearman only": "Spearman only, top 30"}
    r["label"] = [names.get(f, "Random 30 features (mean of 3)") for f in r["features"]]
    r = r.sort_values("row_pr_auc", ascending=True).reset_index(drop=True)
    n = len(r)
    w, h = 10.0, 1.3 + 0.46 * n + 0.8
    fig, ax = new_fig(w, h, left=3.1, right=0.6, top=1.3, bottom=0.8)
    lo, hi = 0.045, 0.068
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, n - 0.3)
    quiet_axes(ax)
    for i, row in r.iterrows():
        is_wefr, is_all = row["features"] == "WEFR top 30", row["features"] == "all features"
        col = BLUE if is_wefr else (INK2 if is_all else NEUTRAL_MARK)
        ax.plot([lo, row["row_pr_auc"]], [i, i], color=GRID, lw=1.0, zorder=1)
        ax.scatter(row["row_pr_auc"], i, s=95 if is_wefr else 70, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(row["row_pr_auc"] + 0.0006, i, f"{row['row_pr_auc']:.3f}", va="center", fontsize=9.5,
                color=INK, fontweight="semibold" if is_wefr else "normal")
        ax.text(-0.02, i, row["label"], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=INK, fontweight="semibold" if is_wefr else "normal")
    ax.set_yticks([])
    ax.set_xlabel("PR-AUC: how well the scores rank failing drives above healthy ones (higher is better)",
                  fontsize=9, color=MUTED)
    header(fig, "Combining the four votes matches all 111 features with 30, and beats any single vote",
           "Drive model MB1, Random Forest retrained for Sep, Oct and Nov 2019; only the feature set changes.\n"
           "The axis starts at 0.045 to show the gaps; at a fixed threshold most rows catch 160–167 of 512 failing "
           "drive-months.", h)
    footer(fig, "python -m src.experiment_wefr --models MB1  ·  sampled evaluation with held-out healthy drives",
           h)
    save(fig, out)


# ---------------------------------------------------------------- 3. failure modes (MC1)
MODE_NAMES = {"MC1": ["Media errors", "Offline-error bursts", "Accelerated wear", "Silent (no SMART signal)"]}
MODE_COLORS = [BLUE, ORANGE, AQUA, NEUTRAL_MARK]


def fig_failure_modes(out_heat, out_time, model, cfg):
    rep = ROOT / cfg["paths"]["reports"] / "week3"
    mean = pd.read_csv(rep / f"failure_modes_{model}_mean_shap.csv", index_col=0)
    tab = pd.read_csv(rep / f"failure_modes_{model}_monthly.csv", index_col=0)      # failures per month x mode
    tab.index, tab.columns = pd.PeriodIndex(tab.index, freq="M"), tab.columns.astype(int)
    k = len(mean)
    names = MODE_NAMES.get(model, [f"Mode {i}" for i in range(k)])
    counts = tab.sum()
    # columns: SMART attributes (features of one attribute summed), the 6 strongest overall
    attr = mean.T.groupby(mean.columns.str.split("_").str[1]).sum().T
    cols = attr.abs().max().sort_values(ascending=False).index[:6]
    m = attr[cols]

    w, h = 10.0, 1.3 + 0.62 * k + 1.15
    fig, ax = new_fig(w, h, left=2.75, right=0.35, top=1.3, bottom=1.15)
    lim = float(np.abs(m.values).max())
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(k - 0.5, -0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    gap = 0.04                                                        # surface gap between cells
    for i in range(k):
        for j in range(len(cols)):
            v = m.values[i, j]
            ax.add_patch(Rectangle((j - 0.5 + gap, i - 0.5 + gap), 1 - 2 * gap, 1 - 2 * gap,
                                   facecolor=DIVERGING(0.5 + v / (2 * lim)), edgecolor="none"))
            if abs(v) >= 0.15:                                       # label only the cells that matter
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.5,
                        color="#ffffff" if abs(v) > 0.6 * lim else INK)
        ax.text(-0.012, i - 0.12, names[i], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=INK, fontweight="semibold")
        ax.text(-0.012, i + 0.2, f"{counts.get(i, 0):,} drives · {counts.get(i, 0) / counts.sum():.0%}",
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks([])
    ax.set_xticks(range(len(cols)), [textwrap.fill(SMART.get(c, f"SMART {c}"), 14) + f"\nSMART {c}" for c in cols],
                  fontsize=8.5, color=INK2, linespacing=1.25)
    ax.xaxis.tick_bottom()
    header(fig, f"{model} failure modes: which SMART factors push each group of failed drives toward \"will fail\"",
           "Mean SHAP contribution per failure mode (features of one SMART attribute summed). Red = pushes toward "
           "failure,\nblue = toward healthy; only values of ±0.15 or more are printed.", h)
    footer(fig, f"k-means on the SHAP vectors of {counts.sum():,} failed drives at their last log; "
                "python -m src.explain --models " + model, h)
    save(fig, out_heat)

    # timeline
    w, h = 10.0, 4.4
    fig, ax = new_fig(w, h, left=0.75, right=0.35, top=1.35, bottom=0.75)
    xs = np.arange(len(tab))
    ax.set_xlim(-0.8, len(tab) - 0.2)
    ax.set_ylim(0, tab.sum(axis=1).max() * 1.12)
    quiet_axes(ax, "y")
    bw = 0.72
    bottom = np.zeros(len(tab))
    gap_y = (ax.get_ylim()[1] / (ax.get_window_extent().height)) * 2 * fig.dpi / 100   # 2 px surface gap
    for c in tab.columns:
        v = tab[c].to_numpy(float)
        for x_, b_, v_ in zip(xs, bottom, v):
            if v_ > 0:
                ax.add_patch(Rectangle((x_ - bw / 2, b_ + (gap_y if b_ > 0 else 0)), bw,
                                       max(v_ - (gap_y if b_ > 0 else 0), 0), facecolor=MODE_COLORS[c],
                                       edgecolor="none", zorder=3))
        bottom += v
    ticks = [i for i, p in enumerate(tab.index) if p.month in (1, 4, 7, 10)]
    ax.set_xticks(ticks, [f"{tab.index[i]:%b}\n{tab.index[i].year}" if tab.index[i].month == 1 else f"{tab.index[i]:%b}"
                          for i in ticks], fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis="y", labelsize=8.5, labelcolor=MUTED)
    # legend in one row above the plot
    lx = 0.0
    for c in tab.columns:
        ax.add_patch(Rectangle((lx, 1.03), 0.016, 0.035, transform=ax.transAxes, facecolor=MODE_COLORS[c],
                               edgecolor="none", clip_on=False))
        t = ax.text(lx + 0.022, 1.047, names[c], transform=ax.transAxes, fontsize=9, color=INK2, va="center")
        fig.canvas.draw()
        lx += 0.022 + t.get_window_extent().width / ax.get_window_extent().width + 0.03
    # annotate the two bursts the text talks about
    peak2 = int(tab[2].to_numpy().argmax()) if 2 in tab.columns else None
    peak1 = int(tab[1].to_numpy().argmax()) if 1 in tab.columns else None
    for p, text in [(peak1, "Offline-error burst"), (peak2, "2019 surge: accelerated wear")]:
        if p is None:
            continue
        top = tab.sum(axis=1).iloc[p]
        ax.annotate(text, (p, top), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9,
                    color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
    header(fig, f"{model} failures per month, by failure mode",
           "Two bursts with different signatures: offline uncorrectable errors (orange), then a long wear-driven "
           "surge (aqua).", h, x=0.25)
    footer(fig, "Failure month from the Alibaba failure tickets; modes as in the heatmap above.", h)
    save(fig, out_time)


# ---------------------------------------------------------------- 4. SMART visibility
def fig_visibility(out, cfg):
    v = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "smart_visibility.csv")
    v = v[v["failing_drives"] >= 20].sort_values("failing: any counter changed in 30d").reset_index(drop=True)
    n = len(v)
    w, h = 10.0, 1.5 + 0.72 * n + 0.8
    fig, ax = new_fig(w, h, left=1.9, right=0.6, top=1.5, bottom=0.8)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.7, n - 0.3)
    quiet_axes(ax)
    bh = bar_height_px(ax, 13)
    for i, row in v.iterrows():
        for off, key, col in [(+0.17, "failing: any counter changed in 30d", ORANGE),
                              (-0.17, "healthy: any counter changed in 30d", BLUE)]:
            val = row[key]
            rounded_hbar(ax, i + off, 0, max(val, 0.0015), bh, col)
            ax.text(val + 0.006, i + off, f"{val:.0%}" if val >= 0.01 else f"{val:.1%}", va="center", fontsize=9,
                    color=INK if col == ORANGE else INK2)
        ax.text(-0.02, i + 0.1, row["model"], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=INK, fontweight="semibold")
        ax.text(-0.02, i - 0.22, f"{row['failing_drives']:,} failing", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for lx, col, lab in [(0.0, ORANGE, "Failing drives (last 30 days before failure)"),
                         (0.42, BLUE, "Healthy drives (same months)")]:
        ax.add_patch(Rectangle((lx, 1.02), 0.022, 0.03, transform=ax.transAxes, facecolor=col, edgecolor="none",
                               clip_on=False))
        ax.text(lx + 0.03, 1.035, lab, transform=ax.transAxes, fontsize=9, color=INK2, va="center")
    header(fig, "Prediction only works where failures show up in SMART first",
           "Share of drives whose NAND error counters changed in the 30 days before failure (failing) or in the same "
           "months (healthy).\nMB1: half of failing drives vs almost no healthy ones. MC1: 5% vs 4% — no model can "
           "separate them.", h)
    footer(fig, "Sep–Nov 2019; counters: reallocated sectors, bad blocks, program / erase fails, uncorrectable and "
                "CRC errors (per drive model).", h)
    save(fig, out)


# ---------------------------------------------------------------- 5. lead time (MB1)
def fig_leadtime(out, cfg, model="MB1"):
    from src.leadtime import analyse
    r = analyse(model, "Random Forest", cfg)
    h = 5.1
    fig = plt.figure(figsize=(10.0, h), dpi=DPI)
    ax1 = fig.add_axes([0.075, 0.16, 0.37, 0.52])
    ax2 = fig.add_axes([0.585, 0.16, 0.39, 0.52])
    # left: recall with at least L days of warning
    L = np.array(list(r["recall_at_L"].keys()))
    rec = np.array(list(r["recall_at_L"].values()))
    keep = L <= 14
    quiet_axes(ax1, "y")
    ax1.plot(L[keep], rec[keep], color=ORANGE, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    for l_, txt, dy in [(0, f"{rec[0]:.0%} caught\nwith any warning", 10), (3, f"{rec[3]:.1%} caught with\n3+ days warning", 12)]:
        ax1.scatter(l_, rec[l_], s=60, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax1.annotate(txt, (l_, rec[l_]), xytext=(10, dy), textcoords="offset points", fontsize=9, color=INK,
                     va="bottom")
    ax1.set_xlim(-0.5, 14.5)
    ax1.set_ylim(0, 0.8)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax1.set_xlabel("Minimum warning (days before failure)", fontsize=9, color=MUTED)
    ax1.tick_params(labelsize=8.5)
    ax1.set_title("Failing drives caught with at least this much warning", loc="left", fontsize=10.5, color=INK)
    # right: score run-up
    tr = r["_traj"].sort_index()
    tr = tr[tr.index <= 60]
    quiet_axes(ax2, "y")
    ax2.plot(-tr.index, tr["median"], color=ORANGE, lw=2, zorder=3, solid_capstyle="round")
    ax2.axhline(r["_healthy_median"], color=BLUE, lw=2, zorder=3)
    ax2.set_xlim(-61, 4)
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks([-60, -45, -30, -15, 0], ["60", "45", "30", "15", "0"])
    ax2.set_xlabel("Days before failure", fontsize=9, color=MUTED)
    ax2.tick_params(labelsize=8.5)
    # the two lines run close together: label them from above with thin leader lines
    for xv, yv, text, ty in [(-52, float(tr["median"].loc[52]) if 52 in tr.index else 0.14, "Failing drives (median)", 0.42),
                             (-30, r["_healthy_median"], "Healthy drives (median)", 0.30)]:
        ax2.annotate(text, (xv, yv), xytext=(xv, ty), fontsize=9, color=INK, ha="center", va="bottom",
                     arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=2, shrinkB=1))
    last = tr["median"].loc[tr.index.min()]
    ax2.scatter(0, last, s=60, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax2.annotate(f"jumps to {last:.2f}\non the last day", (0, last), xytext=(-10, -4), textcoords="offset points",
                 ha="right", va="top", fontsize=9, color=INK)
    ax2.set_title("Model score as failure approaches", loc="left", fontsize=10.5, color=INK)
    header(fig, f"{model}: SMART gives about one day of warning, not 30",
           f"First alarms come a median of {r['lead_median_days']:.0f} day before the failure ticket "
           f"({r['drives_full_runup']} drives failing Oct–Nov 2019). The score stays flat until the last day:\n"
           "a strong detector of a failure in progress — enough to drain a drive — not a weeks-ahead forecast.", h)
    footer(fig, "Random Forest, thresholds from validation, alarms as they would have been raised; "
                "python -m src.leadtime", h)
    save(fig, out)


# ---------------------------------------------------------------- 6. how much the four votes help (bootstrap CIs)
def fig_wefr_gain(out, cfg, model="MB1"):
    r = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_ci.csv")
    r = r[r["variant"] != "WEFR top 30"]
    names = {"all features": "All 111 features, no selection", "Pearson only": "Pearson vote only",
             "Spearman only": "Spearman vote only", "RF importance only": "RF importance vote only",
             "XGBoost gain only": "XGBoost gain vote only", "random 30 (mean of 3)": "30 random features"}
    order = ["random 30 (mean of 3)", "XGBoost gain only", "Spearman only", "Pearson only", "RF importance only",
             "all features"]
    r = r.set_index("variant").loc[order].reset_index()
    n = len(r)
    w, h = 10.0, 1.45 + 0.6 * n + 0.85
    fig, ax = new_fig(w, h, left=2.7, right=2.35, top=1.45, bottom=0.85)
    lo, hi = -0.2, 0.5
    ax.set_xlim(lo, hi)
    ax.set_ylim(n - 0.4, -0.6)
    quiet_axes(ax)
    ax.axvline(0, color=INK2, lw=1.0, zorder=2)
    for i, row in r.iterrows():
        sig = row["rel_lo"] > 0 or row["rel_hi"] < 0
        col = BLUE if sig else NEUTRAL_MARK
        ax.plot([row["rel_lo"], row["rel_hi"]], [i, i], color=col, lw=2.2, solid_capstyle="round", zorder=3)
        ax.scatter(row["wefr_relative_change"], i, s=80, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(-0.02, i, names[row["variant"]], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=INK)
        verdict = "better" if row["rel_lo"] > 0 else ("worse" if row["rel_hi"] < 0 else "no clear difference")
        ax.text(1.02, i - 0.12, f"{row['wefr_relative_change']:+.0%}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=11, color=INK, fontweight="semibold")
        pc = lambda v: f"{v:+.1%}" if abs(v) < 0.01 else f"{v:+.0%}"
        ax.text(1.02, i + 0.2, f"{verdict} · 95% CI {pc(row['rel_lo'])} to {pc(row['rel_hi'])}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, color=MUTED)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0, ))
    ax.set_xlabel("Change in PR-AUC when using the four votes instead (right of 0 = four votes better)",
                  fontsize=9, color=MUTED)
    ax.text(0.015, -0.45, "four votes better →", fontsize=8.5, color=MUTED, ha="left")
    ax.text(-0.015, -0.45, "← four votes worse", fontsize=8.5, color=MUTED, ha="right")
    wefr = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week2" / "experiment_wefr_ci.csv").set_index("variant")
    header(fig, "How much the four votes improve the model: +6–13% over any single vote, +22% over random",
           f"{model}, Sep–Nov 2019, same Random Forest and time split for every row; PR-AUC of the four votes = "
           f"{wefr.loc['WEFR top 30', 'pr_auc']:.3f}. Dots: change in PR-AUC;\nlines: 95% interval from "
           "300 bootstrap resamples of drives. Against all 111 features there is no clear difference — "
           "the same\nranking quality from 30 features.", h)
    footer(fig, "python -m src.experiment_wefr --models MB1 && python -m src.experiment_wefr_ci --model MB1  ·  "
                "sampled evaluation, held-out healthy drives", h)
    save(fig, out)


# ---------------------------------------------------------------- 7. SHAP factor scores across all failing drives
def fig_shap_factors(out, cfg, model="MB1"):
    f = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week3" / f"shap_factors_{model}.csv", dtype={"smart_id": str})
    d = pd.read_csv(ROOT / cfg["paths"]["reports"] / "week3" / f"shap_drives_{model}.csv")
    n_c, n_m = int((d["group"] == "caught").sum()), int((d["group"] == "missed").sum())
    f = f.sort_values("push_caught", ascending=False).head(7).reset_index(drop=True)
    n = len(f)
    groups = [("push_caught", ORANGE, f"Failing, caught by ALARM ({n_c})"),
              ("push_missed", BLUE, f"Failing, missed ({n_m})"),
              ("push_healthy", NEUTRAL_MARK, "Healthy drives")]
    w, h = 10.0, 1.75 + 0.74 * n + 0.85
    fig, ax = new_fig(w, h, left=2.6, right=1.9, top=1.75, bottom=0.85)
    ax.set_xlim(-0.03, 0.27)
    ax.set_ylim(n - 0.45, -0.55)
    quiet_axes(ax)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=2)
    bh = bar_height_px(ax, 10)
    for i, row in f.iterrows():
        for k, (col, colr, _) in enumerate(groups):
            v = row[col]
            yy = i + (k - 1) * 0.25
            rounded_hbar(ax, yy, 0, v if abs(v) > 0.0005 else 0.0005 * np.sign(v or 1), bh, colr)
            if k == 0 or abs(v) >= 0.02:
                ax.text(max(v, 0) + 0.004, yy, f"{v:+.2f}", va="center", fontsize=8.5,
                        color=INK if k == 0 else INK2)
        sid = row["smart_id"]
        ax.text(-0.02, i - 0.08, SMART.get(sid, f"SMART {sid}"), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=10.5, color=INK, fontweight="semibold")
        ax.text(-0.02, i + 0.15, f"SMART {sid}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.5, color=MUTED)
        share = row["top_reason_caught"]
        ax.text(1.03, i - 0.1, f"{share:.0%}" if share >= 0.005 else "—", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=11, color=INK, fontweight="semibold")
    ax.text(1.03, -0.5, "main reason for\ncaught drives", transform=ax.get_yaxis_transform(), ha="left",
            va="bottom", fontsize=8.5, color=MUTED, linespacing=1.2)
    ax.set_yticks([])
    ax.set_xlabel("Factor score: mean SHAP contribution to the fail score (+ pushes toward \"will fail\")",
                  fontsize=9, color=MUTED)
    lx = 0.0
    for _, colr, lab in groups:
        ax.add_patch(Rectangle((lx, 1.015), 0.018, 0.022, transform=ax.transAxes, facecolor=colr, edgecolor="none",
                               clip_on=False))
        t = ax.text(lx + 0.026, 1.026, lab, transform=ax.transAxes, fontsize=9, color=INK2, va="center")
        fig.canvas.draw()
        lx += 0.026 + t.get_window_extent().width / ax.get_window_extent().width + 0.04
    header(fig, "SHAP factor scores: what the model looks at when it raises an alarm",
           f"{model}, every failing drive in Sep–Nov 2019 on its highest-score day, explained by that month's "
           "saved Random Forest. Caught drives\nare pushed up by bad blocks, reallocated sectors and used-up "
           "spare blocks (about +0.2 each). On missed drives these factors are\nsilent: they look healthy to "
           "SMART, which is why they are missed.", h)
    footer(fig, "python -m src.shap_factors --model MB1  ·  features of one SMART attribute summed (SHAP is "
                "additive)  ·  healthy: 4,500 sampled drive-days", h)
    save(fig, out)


def main():
    cfg = load_config()
    rep = ROOT / cfg["paths"]["reports"]
    fig_wefr_gain(rep / "week2" / "figures" / "wefr_gain_MB1.png", cfg)
    fig_shap_factors(rep / "week3" / "figures" / "shap_factors_MB1.png", cfg)
    fig_shap_drive(rep / "week3" / "figures" / "shap_drive_MB1_1991.png", cfg=cfg)
    fig_wefr_ablation(rep / "week2" / "figures" / "wefr_ablation_MB1.png", cfg)
    fig_failure_modes(rep / "week3" / "figures" / "failure_modes_MC1_shap.png",
                      rep / "week3" / "figures" / "failure_modes_MC1_timeline.png", "MC1", cfg)
    fig_visibility(rep / "week2" / "figures" / "smart_visibility.png", cfg)
    fig_leadtime(rep / "week3" / "figures" / "leadtime_MB1.png", cfg)


if __name__ == "__main__":
    main()
