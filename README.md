<div align="center">

# SSD Failure Prediction on 475K Alibaba SSDs

**Which SSDs will fail, which SMART factors give them away, and how early can we know?**<br />
A leak-free reproduction of Alibaba's DSN'21 study on 273M daily SMART records, extended with a feature-selection ablation, per-drive SHAP factor scores, SHAP failure-mode discovery and lead-time analysis.

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
<img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
<img src="https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Boosting-2E7D32?style=flat-square" alt="XGBoost and LightGBM" />
<img src="https://img.shields.io/badge/SHAP-Explainability-8E44AD?style=flat-square" alt="SHAP" />

| **+6–13%** | **+22%** | **bad blocks +0.23** | **~1 day** |
|:---:|:---:|:---:|:---:|
| PR-AUC gain from combining the<br />four votes vs any single vote | gain vs 30 random features<br />(95% intervals above zero) | SHAP factor score on caught failing<br />drives; ~0 on missed and healthy | real warning time from SMART,<br />not the 30 days the label suggests |

<img src="reports/week2/figures/wefr_k_MB1.png" alt="Feature-selection comparison on MB1: PR-AUC against the number of features kept (5 to 111); the four votes combined (bold blue) beat every single vote (Pearson, Spearman, RF importance, XGBoost gain) and random features at 10, 30 and 45 features, tie at 15 to 20, and all methods converge from 60 features at the all-features level 0.062" width="860" />

<img src="reports/week3/figures/shap_q2_embedding_MB1.png" alt="SHAP embedding scatter for MB1: caught failing drives form a separate cloud driven by the bad-block signal; missed failing drives overlap healthy drives; false alarms marked" width="700" />
[What this project adds](#what-this-project-adds) · [Reproduction results](#reproduction-results) · [Technical readout](reports/readout.md) · [Explained for engineers (PDF)](reports/explain_to_engineers.pdf) · [Quick start](#quick-start)

</div>

## What this project adds

The Alibaba release is a dataset with a paper, not a code base. Everything here — pipeline, evaluation and the four analyses below — was built and measured in this project. Headline reproduction: **73% precision / 32% recall on drive model MB1** (paper: 75% / 34%).

### 1. How much the four votes improve performance

The paper's feature selection (WEFR) ranks every feature with four methods — |Pearson|, |Spearman|, Random Forest importance and XGBoost gain — and keeps the 30 with the best average rank. To measure what that buys, the same Random Forest (MB1, Sep–Nov 2019, retrained each month, threshold from validation) was trained on the top k features of each ranking, for k = 5 to 111. This is the standard feature-selection comparison — performance against the number of features kept, one line per method — the format the WEFR paper uses to compare against the share of features kept and scikit-learn's RFECV example uses.

**Performance vs number of features** (chart at the top; PR-AUC = how well scores rank failing drives above healthy ones, averaged over the three months):

| Features kept | 5 | 10 | 15 | 20 | **30** | 45 | 60 | 80 | all 111 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Four votes combined** | 0.009 | **0.050** | 0.051 | 0.050 | **0.063** | **0.066** | 0.064 | 0.063 | 0.062 |
| Best single vote | 0.040 | 0.047 | 0.047 | 0.053 | 0.058 | 0.060 | 0.065 | 0.066 | 0.062 |
| Random features | 0.019 | 0.041 | 0.053 | 0.052 | 0.054 | 0.056 | 0.061 | 0.063 | 0.062 |

- **The four votes give the best ranking at 10, 30 and 45 features** — at 30 features 0.063 vs 0.055–0.058 for any single vote and 0.054 for random; at 45 features 0.066 (tied for the highest value of any method), above using all 111 (0.062). At 15–20 features they are level with the best single vote and with random features (0.050–0.053).
- **With very few features (5) a single vote is better**, and **from 60 features up every method converges**: once most features are kept, which ones are dropped hardly matters.
- **F0.5 at a fixed threshold** (the paper's metric; in [experiment_wefr_k.csv](reports/week2/experiment_wefr_k.csv)) does not separate the methods: the same 111 features scored 0.666 here and 0.645 in an earlier run with a different column order, so differences of about ±0.02 are noise. The paper reports up to +22% F0.5 over all features; on this data and this metric that gain does not appear.

**At 30 features, with confidence intervals:** the change in PR-AUC from using the four votes, with a 95% interval from 300 bootstrap resamples of drives (paired: every feature set is scored on the same drives; PR-AUC pooled over the three months, so values differ slightly from the table above).

| Four votes compared with… | PR-AUC of that set | **Change from using the four votes** | 95% interval | Verdict |
|---|:---:|:---:|:---:|---|
| 30 random features (mean of 3 draws) | 0.049 | **+22%** | +3% to +47% | better |
| XGBoost gain vote only | 0.053 | **+13%** | +5% to +22% | better |
| Spearman vote only | 0.053 | **+12%** | +6% to +27% | better |
| Pearson vote only | 0.054 | **+10%** | +3% to +17% | better |
| RF importance vote only | 0.056 | **+6%** | +0.5% to +14% | better |
| All 111 features, no selection | 0.061 | −2% | −11% to +12% | no clear difference |

Four votes combined: PR-AUC 0.060 with 30 features.

- **Combining the votes is worth 6–13% over any one of them**, and every interval is above zero: each method sees the data differently (Pearson only linear relations and is sensitive to the huge outliers SMART counters have; Spearman only order; the tree methods interactions), so their agreement is a more reliable signal than any one of them.
- **Against using every feature there is no measurable gain** — the four votes keep the same ranking quality with 30 of 111 features, which makes the model smaller and every explanation shorter.
- At a fixed alarm threshold the differences are smaller than the noise: apart from RF-only (140), every set catches 160–167 of the 512 failing drive-months.

Reproduce: `python -m src.experiment_wefr_k --models MB1` → [experiment_wefr_k.csv](reports/week2/experiment_wefr_k.csv) (curve, about 40 min); `python -m src.experiment_wefr --models MB1 && python -m src.experiment_wefr_ci --model MB1` → [experiment_wefr_ci.csv](reports/week2/experiment_wefr_ci.csv) (intervals); charts: `python -m src.shap_plots --k`.

### 2. How SHAP explains the result and scores each factor

A Random Forest gives one number per drive. SHAP splits that number exactly into one contribution per feature: *score = average drive + Σ factor contributions*. Summing the raw, normalised and trend features of each SMART attribute (allowed, because SHAP is additive) gives every factor a **score** for every drive. Feature importance from the trees (MDI) only says what matters on average; SHAP says what matters *for this drive, today*, and in which direction.

The analysis follows the reasoning of Lundberg et al., *From local explanations to global understanding with explainable AI for trees* (Nature Machine Intelligence, 2020): start from a question about the model and answer it with many per-drive explanations. Every question here is about what the model actually did on MB1 in the three test months (Sep–Nov 2019, each month's saved model, nothing retrained): **167 failing drives caught, 345 missed, 5 false alarms**. One row per drive: failing drives on their highest-score day, 1,500 random healthy drive-days per month as the reference.

**Q1 — Which factors drive the fail score of failing drives?** (beeswarm: one dot per failing drive and factor; x = how much that factor pushes the drive's score; colour = the factor's reading that day, red = high)

<p align="center"><img src="reports/week3/figures/shap_q1_beeswarm_MB1.png" alt="SHAP beeswarm of 512 failing MB1 drives: reallocated sectors, runtime bad blocks and unused reserved blocks split into a cluster at about -0.01 and a cluster of red dots at +0.15 to +0.32; power-on hours, data written, wear-range delta and data read spread between -0.1 and +0.1" width="100%" /></p>

A beeswarm shows both how *hard* a factor pushes and how *many* drives it pushes, which an average mixes into one number (the point Lundberg et al. make about summary plots). Measured on the 512 failing drives:

- **One decisive signal.** When a NAND block wears out, the controller retires it (SMART 183, runtime bad blocks), remaps its data (SMART 5, reallocated sectors) and uses a spare block (SMART 180 goes down). On MB1 the three counters move on exactly the same drives, so they are one signal. It acts on **35%** of failing drives (the separate cluster on the right of the top three rows) and then pushes the score by a median **+0.66** in total — on its own enough to cross the alarm threshold (0.50–0.64).
- **Several weak ones.** Power-on hours, data written and wear-range delta push 21–25% of failing drives by more than 0.05, but only by about **+0.07**. Added up they rarely reach the threshold.

**How the weak factors act** (dependence scatters: x = the factor's reading, y = its SHAP value, colour = the factor shap finds it interacts with most; one dot per explained drive, failing and healthy)

<p align="center"><img src="reports/week3/figures/shap_q1_dependence_MB1.png" alt="SHAP dependence scatters for MB1: power-on hours pushes about -0.02 below 9,000 hours, about +0.01 from 10,000 hours and up to +0.13 around 20,000 hours, coloured by wear-range delta; data written pushes about -0.01 for most drives, rises above 0.9e12, and a group of heavily read drives at 1.0e12 is pushed down to -0.05, coloured by data read" width="100%" /></p>

Which variables to plot as scatters was decided from the data, not by eye:

| Factor | Plotted? | Why |
|---|:---:|---|
| Runtime bad blocks (183), reallocated sectors (5) | no | identical on MB1 (Spearman 1.00) and 0 on 96% of drives, so a scatter is two blobs; shown in Q2 instead |
| Unused reserved blocks (180) | no | moves with the bad-block counters (a spare is used when a block is retired); shown in Q2 with them |
| **Power-on hours (9)** | **yes** | continuous (3,767 distinct readings), weakly related to the others (Spearman ≤ 0.39) |
| **Data written (241)** | **yes** | continuous; the stronger of a near-duplicate pair |
| Wear-range delta (177) | no | Spearman 0.95 with data written (wear follows writes) |

The colour is shap's own interaction pick (`shap.utils.approximate_interactions`), limited to factors that matter (mean \|SHAP\| ≥ 0.01): unrestricted it colours power-on hours by power cycles, a factor with almost no effect.

- **Power-on hours** raises risk in steps: drives younger than about 9,000 hours (~1 year) are pushed toward healthy (−0.02), drives over 10,000 hours slightly toward fail (+0.01), and around 20,000 hours (~2.3 years) some reach +0.13.
- **Data written** pushes little for most drives; above about 0.9 × 10¹² (vendor units) it rises, except for a group of heavily *read* drives (red) at 1.0 × 10¹², which the model treats as less risky. These are model patterns, not causes.

**Q2 — What separates the model's outcomes?** (local explanation embedding, after Lundberg et al. Fig. 6: every explained drive placed by the SHAP of its two factor families; group sizes in brackets)

<p align="center"><img src="reports/week3/figures/shap_q2_embedding_MB1.png" alt="SHAP embedding scatter for MB1: x = SHAP of the bad-block signal, y = SHAP of wear and workload; healthy and missed failing drives overlap in one column at x about 0; caught failing drives form a separate cloud at x 0.45 to 0.8; three false alarms sit inside the caught cloud and two at the top of the healthy column with high wear and workload SHAP" width="85%" /></p>

- **Two clouds, set by the bad-block signal (x).** 165 of 167 caught drives are in the right cloud; 333 of 345 missed drives sit in the left column, on top of the healthy drives (both have a median bad-block SHAP of −0.03). The misses are not a modelling error: to SMART those drives look healthy.
- **Wear and workload (y) rarely decide.** Inside the left column they move a drive up by at most ~0.3 — enough for only 2 caught drives and 2 false alarms (top of the column).
- **The 5 false alarms are 3 drives:**
  - **One drive alarmed in all three months** (the 3 crosses inside the caught cloud). It has 2 bad blocks — the same signature as caught drives — but had not failed by the end of the data (31 Dec 2019). Its bad blocks appeared and then stopped growing; SMART cannot tell it from a drive about to fail.
  - **Two November alarms with no bad blocks** (top of the left column), pushed by data written, data read and wear-range delta (+0.10 to +0.16 each). With one month of follow-up left in the data, it is too early to say whether they fail later.
- **2 early alarms** (triangles: failed 36 and 46 days later, outside the 30-day label), one in each cloud. They count as false alarms in the metrics but the alarm was right.

Per alarm: [shap_false_alarms_MB1.csv](reports/week3/shap_false_alarms_MB1.csv) (no drive IDs).

**How the score is built, drive by drive** (decision plot, November model: each line is one drive, starting at the average score at the bottom and adding one factor per row; dashed = false alarms):

<p align="center"><img src="reports/week3/figures/shap_q2_decision_MB1.png" alt="SHAP decision plot for the November MB1 model: lines for 222 failing drives and 3 false alarms; most lines stay near 0.1 to 0.3 until the top three rows, where the bad-block drives jump past the alarm threshold of 0.50 to about 1.0; two dashed false-alarm lines cross the threshold through data written, data read and wear-range delta" width="100%" /></p>

Most lines stay between 0.1 and 0.3 through the weaker factors; the bad-block drives jump past the 0.50 threshold only in the top three rows. Two of the dashed false alarms cross it through workload factors instead.

**Q3 — Do failing drives fall into groups?** (one column per failing drive in November, ordered by hierarchical clustering of their SHAP values; the line on top is the fail score)

<p align="center"><img src="reports/week3/figures/shap_heatmap_MB1.png" alt="SHAP clustering heatmap of 222 failing MB1 drives: a left group of about 73 drives with strong red bad-block, reallocated-sector and spare-block contributions and high fail scores, and a right group of about 150 drives with only weak wear and workload contributions and low scores" width="100%" /></p>

Clustering all 512 failing drives of the three months the same way (Ward linkage on SHAP vectors; the silhouette score clearly prefers two groups: 0.78 for k = 2, 0.46 for k = 3):

| Group | Drives | Caught | Median warning (caught drives) | Mean score | What pushes them |
|---|:---:|:---:|:---:|:---:|---|
| **Bad-block failures** | 177 (35%) | **93%** | 1 day | 0.83 | reallocated sectors +0.23, bad blocks +0.23, spare blocks +0.19 |
| **Silent failures** | 335 (65%) | 0.6% | — | 0.15 | wear-range delta, power-on hours, data written, about +0.03 each |

The model is a reliable detector for the first group and blind to the second. The warning for the first group is short: the bad-block signal appears about one day before the failure ticket (see section 4).

**Q4 — Are the reasons stable over time?** Lundberg et al. monitor SHAP over a deployment to find drift. Here: mean SHAP value on caught drives, per monthly model.

| Factor | Sep 2019 model (45 caught) | Oct 2019 model (47) | Nov 2019 model (75) |
|---|:---:|:---:|:---:|
| Runtime bad blocks (183) | +0.23 | +0.19 | +0.26 |
| Reallocated sectors (5) | +0.21 | +0.27 | +0.22 |
| Unused reserved blocks (180) | +0.19 | +0.19 | +0.19 |
| Power-on hours (9) | +0.06 | +0.05 | +0.03 |
| Data written (241) | +0.03 | +0.03 | +0.02 |
| Wear-range delta (177) | +0.03 | +0.03 | +0.02 |

The same three factors carry the alarm in every monthly model, and nothing else gains weight. The explanation is a property of how MB1 drives fail, not of one month's training data.

**Limits.** SHAP shows what the model learned from correlations in SMART, not what causes a failure (the `shap` documentation makes the same warning). The SMART attribute names are the common interpretation; Alibaba publishes only attribute IDs.

Reproduce: `python -m src.shap_analysis` → Q1–Q4 tables in [reports/week3](reports/week3/) (`shap_reach_strength_MB1.csv`, `shap_outcomes_MB1.csv`, `shap_false_alarms_MB1.csv`, `shap_groups_MB1.csv`, `shap_stability_MB1.csv`); the per-drive table stays local (it lists drive IDs). `python -m src.shap_charts` draws the Q1 and Q2 charts with the shap library's own plots and style (variable selection in its header); `python -m src.shap_plots` the clustering heatmap. All use the saved monthly models; nothing is retrained.
### 3. SHAP failure modes: drives that fail for the same reason have similar factor scores

For every failed drive, take its SHAP vector on its last day and cluster (k-means, k by silhouette). Each cluster is a failure mode, described by its top factors and by *when* its failures happened.

<p align="center">
  <img src="reports/week3/figures/failure_modes_MC1_shap.png" alt="MC1 failure modes from SHAP: media errors driven by uncorrectable errors and reserved blocks; offline-error bursts driven by offline uncorrectable errors; accelerated wear driven by erase count; a silent mode with no SMART signal" width="100%" />
  <img src="reports/week3/figures/failure_modes_MC1_timeline.png" alt="MC1 failures per month by mode: an offline-error burst in Nov 2018 and a wear-driven surge from May to Oct 2019" width="100%" />
</p>

- **MC1 (TLC): 4 modes.** Mode 2, driven by erase count, is 67% of all MC1 failures and almost the whole 2019 surge. These drives had 1.2–5× the erase count of healthy drives of the same age (a one-off check, not yet scripted), yet failed with ~95% of rated endurance left: **early wear-out under heavy program/erase cycling**. Mode 1 (offline uncorrectable errors) comes in bursts — a batch or firmware suspect.
- **Vendors fail differently:** bad-block bursts (MB1), power-loss-protection faults (vendor A), wear, offline errors and heat (vendor C). Details: [reports/week3](reports/week3/README.md).

### 4. Lead time and SMART visibility: how early, and where prediction can work at all

- **SMART warns ~1 day ahead, not 30.** On MB1 the first alarm comes a median of 1 day before the failure ticket; 1.2% of failures are caught ≥ 3 days ahead. A strong *detector* (enough to drain a drive), not a weeks-ahead forecast.
- **SMART visibility** — the share of failing drives whose NAND error counters moved in the 30 days before — predicts before any model where prediction can work: 49% on MB1 vs 5–21% elsewhere. Where it is low, the system raises no alarms instead of flooding engineers.

<p align="center">
  <img src="reports/week3/figures/leadtime_MB1.png" alt="MB1 lead time: 68% of failing drives caught with any warning, 1.2% with 3 or more days; the median score of failing drives stays flat and jumps to 0.85 on the last day" width="100%" />
  <img src="reports/week2/figures/smart_visibility.png" alt="Share of drives whose NAND error counters changed in the 30 days before failure: MB1 49% of failing vs 0.2% of healthy; MB2 21%, MA2 15%, MC2 7%, MC1 5% vs 4% of healthy" width="100%" />
</p>

## Why this project

SSD failures are rare (0.02–0.29% of daily records are within 30 days of a failure) but costly: data loss, emergency replacement, lost capacity. Operators need a short list of drives they can trust, early enough to act. A model that says "always healthy" is more than 99.7% accurate and useless, so this project never reports accuracy: everything is measured per drive — precision of alarms, recall of failing drives, false alarms per month and warning time.

## Background in 60 seconds

| Term | Meaning here |
|---|---|
| **SSD, NAND** | A solid-state drive stores data in NAND flash memory, organised in blocks that wear out with writing |
| **MLC / TLC** | NAND storing 2 / 3 bits per cell; TLC packs more data but tolerates fewer write cycles |
| **SMART** | Counters every drive reports about itself each day: reallocated sectors, bad blocks, erase and program failures, wear, temperature, CRC errors, total writes |
| **Drive model** | One of 6 anonymised SSD models from 3 vendors (MA1, MA2, MB1, MB2, MC1, MC2); each reports SMART differently, so each gets its own model |
| **Label** | A drive-day is positive if the drive fails within the next 30 days |
| **Precision / recall** | Of the drives alarmed, the share that really failed / of the drives that failed, the share alarmed beforehand |
| **PR-AUC** | How well the scores rank failing drives above healthy ones, over all thresholds (random ≈ the failure rate) |
| **Drive-month** | One drive in one test month; a drive failing early in a month can count in two months, so results are also given per unique drive |
| **Lead time** | Days between the first alarm and the failure |
| **WEFR** | The paper's feature selection: rank features with four methods and combine the ranks |
| **SHAP** | Splits one drive's score into a contribution from each feature |

## Method

```text
daily SMART logs ─► 30-day label ─► window features ─► WEFR: 4 rankings → top 30 ─► Random Forest ─► score every drive ─► SHAP reasons
 (273M rows)        (rows after       (1/7/30-day        (Pearson, Spearman,          (one per         (ALARM / WATCH      (per drive, and
                     failure dropped)  changes, jumps)    RF and XGBoost importance)   drive model)     thresholds)         failure-mode clusters)
```

- **Data** — Alibaba daily SMART (DSN'21), 2018–2019, 475K drives. 8.7 GB of zips streamed to Parquet on a 16 GB laptop.
- **Label** — fails within 30 days (configurable); records after the failure are removed because they leak the answer.
- **Features** — raw and normalised SMART, 1/7/30-day changes and 7-day largest jump: NAND error counters *accelerate* before failure, so change matters more than level.
- **Feature selection** — WEFR-style rank aggregation, computed on training rows only, top 30 kept, per drive model.
- **Models** — Logistic Regression, Random Forest (paper settings), XGBoost, LightGBM. Healthy drives are downsampled in training only.
- **Validation** — strictly by time: train on the past, a 30-day purge gap, test each of Sep / Oct / Nov 2019 with a retrained model; healthy drives also held out by drive.

## Reproduction results

Drive-level, test months Sep–Nov 2019, thresholds chosen on validation only. **Exact** = every drive in the fleet scored and every alarm checked against the real failure tickets.

| Drive model | Failing drive-months | **Exact precision / recall** | Paper P / R |
|---|---|---|---|
| **MB1** (MLC) | 512 | **73% / 32%** (~20 false alarms per month in ~41K drives) | 75% / 34% |
| MA1 (MLC) | 142 in Apr–Jun 2019 | 44% / 23% (Apr–May: 56% / 24%) | 63% / 37% |
| MC1 (TLC) | 5,264 | 20% / 0.2% (55 alarms) | 49% / 18% |
| MB2, MA2, MC2 | 111 / 62 / 219 | no alarms — no threshold reaches 50% precision on validation | 52–85% / 19–32% |

Counting each MB1 drive once instead of per month: **83% precision (161 of 194 first alarms), 46% recall (162 of 354)**; of drives with a failure ticket inside the test months, 70% (157 of 224) were alarmed in time. `python -m src.drive_counts` reproduces all of these.

On sampled data, Random Forest and XGBoost tie (F0.5 0.62 each); Logistic Regression is far behind (0.37).

**One command runs it all:** `python run.py --month 2019-11` trains on the past, scores all ~395K drives in about 5 minutes, explains each alarm with SHAP and writes an [HTML report](https://gj6khqpm6d-source.github.io/ssd-failure-prediction-ml/reports/monthly/2019-11/report.html); because the next 30 days are in the data, every alarm is then checked against the real failure tickets.

## Quick start

Requirements: Python 3.12; for the real data about 17 GB of disk (8.7 GB of downloads + 8.2 GB converted).

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q                 # tests on fake data: no download needed
```

Download the data into `data/raw/` (free Tianchi account; see [data/README.md](data/README.md)), then:

```bash
python -m src.load                  # stream zips -> data/interim/smart/model=*/yyyymmdd.parquet (resumable)
python -m src.eda                   # data description -> reports/eda/
python -m src.train                 # reproduction -> reports/week2/
python -m src.leadtime              # lead-time analysis -> reports/week3/
python -m src.explain               # SHAP failure modes -> reports/week3/
python run.py --month 2019-11       # whole fleet -> reports/monthly/2019-11/report.html
python -m src.drive_counts          # drive-month vs unique-drive vs ticket counts
```

All settings (label window, features, thresholds, seeds) are in [configs/default.yaml](configs/default.yaml).

## Project structure

```text
run.py                         One-command monthly pipeline (train, score, explain, backfill, report)
configs/default.yaml           All settings
src/
  load.py                      Stream the daily zips to Parquet
  eda.py                       Data description
  label.py, clean.py           30-day label, leakage removal, cleaning
  features.py                  1/7/30-day changes, rolling features
  feature_select.py            WEFR rank aggregation
  train.py, evaluate.py        Models, time-based split, drive-level metrics
  experiment*.py               Feature-selection ablation, threshold, window and rank-fusion experiments
  figure_drive_shap.py         SHAP factor scores for one alarmed drive
  figures.py                   All README figures in one style (python -m src.figures)
  experiment_wefr_ci.py        Bootstrap intervals for the four-vote comparison
  shap_factors.py              SHAP factor scores for caught, missed and healthy drives
  shap_plots.py                Standard SHAP plots (beeswarm, bar, waterfall) and the four-vote bar chart
  leadtime.py, explain.py      Lead-time analysis, SHAP failure modes
  score.py, report.py          Fleet scoring and the monthly HTML report
  drive_counts.py              Drive-month, unique-drive and ticket recall
  warmup_secom.py              Week-0 warm-up on the UCI SECOM dataset
tests/                         Deterministic tests on fake data
reports/                       Results, figures, readout, interview guide
```

## Deliverables

- [Project plan](reports/project_plan.md) — problem, approach, timeline, risks.
- [Technical readout](reports/readout.md) — write-up, recommendations, limitations.
- [Explanation for engineers](reports/explain_to_engineers.md) ([PDF](reports/explain_to_engineers.pdf)) — the method in plain words, mapped to test-engineering terms.
- [Interview guide](reports/interview_guide.md) — the whole project from 0 to 1.
- Results per stage: [EDA](reports/eda/README.md) · [reproduction](reports/week2/README.md) · [lead time and failure modes](reports/week3/README.md) · [monthly automation](reports/monthly/README.md) · [SECOM warm-up](reports/secom/README.md).

## Limitations

- **Field telemetry, not NAND test data** — whole-SSD SMART logs; die / block / wafer characterisation data is far richer.
- **Training-set construction uses full-period information** — rows and labels are time-separated, but which drives count as healthy, which history of a failed drive is kept and which SMART columns are used were decided from the whole two years; the alarm rule was also tightened after seeing Nov 2019. The effect is not measured.
- **High-precision alarms work for MB1 only** — elsewhere SMART rarely shows the failure coming, and the system correctly raises few or no alarms.
- **A one-day warning** — useful for draining a drive, not for planned replacement weeks ahead.
- **Simplified WEFR** — no J-index outlier step, no automatic feature count, no wear-based model update.

## Data and license

Data: Alibaba SSD SMART logs (Tianchi dataset 95044, DSN'21), licence CC BY-NC-SA. No data or trained models are in this repository; [data/README.md](data/README.md) explains the download. If you use the data, cite the DSN'21 paper below.

## References

- F. Xu et al., "General Feature Selection for Failure Prediction in Large-scale SSD Deployment", IEEE/IFIP DSN 2021 — the WEFR paper reproduced here. Dataset and field definitions: [alibaba-edu/dcbrain · ssd_smart_logs](https://github.com/alibaba-edu/dcbrain/tree/master/ssd_smart_logs); download: [Tianchi dataset 95044](https://tianchi.aliyun.com/dataset/dataDetail?dataId=95044).
- Alibaba SSD snapshot dataset (FAST'21): [alibaba-edu/dcbrain · ssd_open_data](https://github.com/alibaba-edu/dcbrain/tree/master/ssd_open_data).
- MVTRF, USENIX FAST'23 (Random Forest for SSD failure prediction): [presentation](https://www.usenix.org/conference/fast23/presentation/zhang).
- FailureMiner, USENIX FAST'26: [slides](https://www.usenix.org/system/files/fast26_slides_wang-shuyang.pdf).
- Solidigm and Alibaba, SSD failure prediction: [IEEE Xplore 9779284](https://ieeexplore.ieee.org/document/9779284).
- S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees", Nature Machine Intelligence 2020 — TreeExplainer and the standard SHAP figures used here: [arXiv:1905.04610](https://arxiv.org/abs/1905.04610).
- Early-life NAND endurance prediction with gradient boosting, IEEE Access 2021: [doi:10.1109/ACCESS.2021.3124604](https://doi.org/10.1109/ACCESS.2021.3124604).
