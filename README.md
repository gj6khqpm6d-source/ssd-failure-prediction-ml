<div align="center">

# SSD Failure Prediction on 475K Alibaba SSDs

**Which SSDs will fail, which SMART factors give them away, and how early can we know?**<br />
A leak-free reproduction of Alibaba's DSN'21 study on 273M daily SMART records, extended with a feature-selection ablation, per-drive SHAP factor scores, SHAP failure-mode discovery and lead-time analysis.

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
<img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
<img src="https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Boosting-2E7D32?style=flat-square" alt="XGBoost and LightGBM" />
<img src="https://img.shields.io/badge/SHAP-Explainability-8E44AD?style=flat-square" alt="SHAP" />

| **30 of 111 features** | **0.09 → 0.98** | **4 failure modes** | **~1 day** |
|:---:|:---:|:---:|:---:|
| four-vote selection keeps the<br />ranking quality of all 111 features | one alarmed drive's score,<br />split into SMART factor scores | found by clustering SHAP vectors<br />in one TLC drive model | real warning time from SMART,<br />not the 30 days the label suggests |

<img src="reports/week3/figures/shap_drive_MB1_1991.png" alt="SHAP split of drive 1991's fail score on 14 Nov 2019: from the average 0.09 to 0.98, driven by unused reserved blocks, runtime bad blocks and reallocated sectors; the drive failed the next day" width="820" />

<sub>Drive 1991 was alarmed on 14 Nov 2019 and failed the next day. SHAP splits its score into one contribution per SMART factor: spare blocks being used up, new bad blocks and reallocated sectors explain most of the jump from 0.09 to 0.98.</sub>

[What this project adds](#what-this-project-adds) · [Reproduction results](#reproduction-results) · [Technical readout](reports/readout.md) · [Explained for engineers (PDF)](reports/explain_to_engineers.pdf) · [Quick start](#quick-start)

</div>

## What this project adds

The Alibaba release is a dataset with a paper, not a code base. Everything here — pipeline, evaluation and the four analyses below — was built and measured in this project. Headline reproduction: **73% precision / 32% recall on drive model MB1** (paper: 75% / 34%).

### 1. The four votes, tested instead of assumed

The paper's feature selection (WEFR) ranks every feature with four methods — |Pearson|, |Spearman|, Random Forest importance and XGBoost gain — and keeps the 30 with the best average rank. Does that help? Same protocol for every row (MB1, Sep–Nov 2019, retrained each month, threshold from validation only); only the feature set changes.

<p align="center"><img src="reports/week2/figures/wefr_ablation_MB1.png" alt="PR-AUC by feature set on MB1: all 111 features 0.064, four votes combined top 30 0.063, RF importance only 0.058, XGBoost gain only 0.056, Pearson only 0.056, Spearman only 0.055, random 30 features 0.051" width="100%" /></p>

| Feature set (MB1) | Features | **PR-AUC** (ranking quality, no threshold) | Precision / recall at the validation threshold |
|---|:---:|:---:|:---:|
| All features, no selection | 111 | 0.064 | 85% / 33% |
| **WEFR top 30 (four votes)** | **30** | **0.063** | 82% / 32% |
| Single vote: XGBoost gain | 30 | 0.056 | 91% / 31% |
| Single vote: RF importance | 30 | 0.058 | 86% / 27% |
| Single vote: Pearson | 30 | 0.056 | 77% / 33% |
| Single vote: Spearman | 30 | 0.055 | 70% / 33% |
| Random 30 (mean of 3 draws) | 30 | 0.051 | 76% / 31% |

What it shows:

- **The four votes do not raise performance; they keep it with a quarter of the features.** All 111 features and the WEFR top 30 rank failing drives equally well (PR-AUC 0.064 vs 0.063). Fewer features means a faster, simpler model and shorter explanations.
- **Combining the votes beats any single vote** on ranking quality (0.063 vs 0.055–0.058), and every method beats a random 30 (0.051): the votes pick real signal.
- **Precision at one threshold is noisy.** XGBoost-only reaches 91% here, but apart from RF-only (140) every row catches 160–167 of the 512 failing drive-months; precision gaps of a few points at one threshold are within noise.

Reproduce: `python -m src.experiment_wefr --models MB1` → [reports/week2/experiment_wefr.csv](reports/week2/experiment_wefr.csv). (Sampled evaluation with held-out healthy drives, as in Week 2; the whole-fleet numbers are for the WEFR model only.)

### 2. SHAP: a score for every factor, for every alarmed drive

A Random Forest gives one number per drive. SHAP splits that number exactly into contributions, one per feature: *score = average drive + Σ factor contributions* (for drive 1991: 0.091 + 0.889 = 0.980, the model's own score). So each alarm comes with its reasons, in SMART terms an engineer can check — every alarm in the monthly report lists its top three. Feature importance from the trees (MDI) only says what matters on average; SHAP says what matters *for this drive, today*, and in which direction.

Reproduce: `python -m src.figure_drive_shap --model MB1 --month 2019-11 --disk 1991 --day 2019-11-14` (uses the saved November model; nothing is retrained).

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
- Early-life NAND endurance prediction with gradient boosting, IEEE Access 2021: [doi:10.1109/ACCESS.2021.3124604](https://doi.org/10.1109/ACCESS.2021.3124604).
