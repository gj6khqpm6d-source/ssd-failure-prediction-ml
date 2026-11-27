<div align="center">

# SSD Failure Prediction on 475K Alibaba SSDs

**Which data-center SSDs will fail soon — and how early can we know?**<br />
A reproduction of Alibaba's DSN'21 study on 273M daily SMART records, with leak-free time-based validation, lead-time analysis and SHAP failure-mode discovery.

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
<img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
<img src="https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Boosting-2E7D32?style=flat-square" alt="XGBoost and LightGBM" />
<img src="https://img.shields.io/badge/SHAP-Explainability-8E44AD?style=flat-square" alt="SHAP" />

| **73% / 32%** | **~1 day** | **4 failure modes** |
|:---:|:---:|:---:|
| precision / recall on drive model MB1,<br />whole fleet — paper: 75% / 34% | real warning time from SMART,<br />not the 30 days the label suggests | in one TLC drive model, incl. an early<br />wear-out mode behind 67% of its failures |

<img src="reports/week2/figures/smart_visibility.png" alt="Share of drives whose NAND error counters changed in the 30 days before failure: MB1 49% of failing vs 0% of healthy; MB2 21%, MA2 15%, MC2 7%, MC1 5% vs 4% of healthy" width="760" />

<sub>Why prediction works on MB1 and not elsewhere: only failures that move a NAND error counter beforehand can be predicted.<br />Half of failing MB1 drives do; on the other drive models 5–21% do, so the system stays silent there instead of flooding engineers.</sub>

**[Example monthly report](https://gj6khqpm6d-source.github.io/ssd-failure-prediction-ml/reports/monthly/2019-11/report.html)** · [Technical readout](reports/readout.md) · [Explained for engineers (PDF)](reports/explain_to_engineers.pdf) · [Quick start](#quick-start)

</div>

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
| **Drive-month** | One drive in one test month; a drive failing early in a month can count in two months, so results are also given per unique drive |
| **Lead time** | Days between the first alarm and the failure |
| **WEFR** | The paper's feature selection: rank features with four methods and combine the ranks |
| **SHAP** | Per-drive explanation of which features pushed the model's score up |

## Method

```text
daily SMART logs ─► 30-day label ─► window features ─► WEFR: 4 rankings → top 30 ─► Random Forest ─► score every drive ─► SHAP reasons
 (273M rows)        (rows after       (1/7/30-day        (Pearson, Spearman,          (one per         (ALARM / WATCH      (per drive, and
                     failure dropped)  changes, jumps)    RF and XGBoost importance)   drive model)     thresholds)         failure-mode clusters)
```

- **Data** — Alibaba daily SMART (DSN'21), 2018–2019, 475K drives. 8.7 GB of zips streamed to Parquet on a 16 GB laptop.
- **Label** — fails within 30 days (configurable); records after the failure are removed because they leak the answer.
- **Features** — raw and normalised SMART, 1/7/30-day changes and 7-day largest jump: NAND error counters *accelerate* before failure, so change matters more than level.
- **Feature selection** — WEFR-style rank aggregation of |Pearson|, |Spearman|, Random Forest and XGBoost importance, top 30 kept, per drive model.
- **Models** — Logistic Regression, Random Forest (paper settings), XGBoost, LightGBM. Healthy drives are downsampled in training only.
- **Validation** — strictly by time: train on the past, a 30-day purge gap, test each of Sep / Oct / Nov 2019 with a retrained model; healthy drives also held out by drive.
- **Explanation** — SHAP per drive; k-means on SHAP vectors of failed drives finds failure modes.

## Results

Drive-level, test months Sep–Nov 2019, thresholds chosen on validation only. **Exact** = every drive in the fleet scored and every alarm checked against the real failure tickets.

| Drive model | Failing drive-months | **Exact precision / recall** | Paper P / R |
|---|---|---|---|
| **MB1** (MLC) | 512 | **73% / 32%** (~20 false alarms per month in ~41K drives) | 75% / 34% |
| MA1 (MLC) | 142 in Apr–Jun 2019 | 44% / 23% (Apr–May: 56% / 24%) | 63% / 37% |
| MC1 (TLC) | 5,264 | 20% / 0.2% (55 alarms) | 49% / 18% |
| MB2, MA2, MC2 | 111 / 62 / 219 | no alarms — no threshold reaches 50% precision on validation | 52–85% / 19–32% |

Counting each MB1 drive once instead of per month: **83% precision (161 of 194 first alarms), 46% recall (162 of 354)**; of drives with a failure ticket inside the test months, 70% (157 of 224) were alarmed in time. `python -m src.drive_counts` reproduces all of these.

On sampled data, Random Forest and XGBoost tie (F0.5 0.62 each); Logistic Regression is far behind (0.37).

**Key findings**

| | Finding | Evidence |
|:--:|---|---|
| ✅ | **Reproduced where the data carries the signal** — MB1 within 2 points of the paper | Whole-fleet backfill, [reports/monthly](reports/monthly/README.md) |
| 🔍 | **Why other models fall short ("SMART visibility")** — only failures whose NAND error counters move beforehand are predictable: 49% of failing MB1 drives vs 5–21% elsewhere (MC1: 5% of failing vs 4% of healthy) | [reports/week2](reports/week2/README.md) |
| ⏱️ | **SMART warns ~1 day ahead, not 30** — median lead time 1 day; 1.2% of MB1 failures caught ≥ 3 days ahead. A strong *detector*, not a weeks-ahead forecast | [reports/week3](reports/week3/README.md) |
| 🧩 | **Failure modes are vendor-specific** — bad-block bursts (MB1), power-loss protection faults (MA), accelerated wear (MC1); MC1's 2019 surge is mostly one early wear-out mode (81% of failures from May 2019) | [reports/week3](reports/week3/README.md) |

<p align="center">
  <img src="reports/week3/figures/leadtime_MB1.png" alt="MB1 lead time: first alarm a median of 1 day before failure; recall drops to about 1% with 2 or more days of warning; the model score stays flat until the last day" width="100%" />
  <br />
  <sub>MB1 lead time: the first alarm comes a median of 1 day before the failure ticket, and the score stays flat until the last day.</sub>
</p>

## One-command demo

`python run.py --month 2019-11` trains on the past, scores all ~395K drives in about 5 minutes, explains each alarm with SHAP and writes an HTML report. Because the next 30 days are in the data, every alarm is then checked against the real failure tickets.

<p align="center">
  <a href="https://gj6khqpm6d-source.github.io/ssd-failure-prediction-ml/reports/monthly/2019-11/report.html"><img src="docs/report_preview.png" alt="Top of the November 2019 fleet report: 394,510 drives scored, 143 ALARM, 439 WATCH, and a table by drive model" width="100%" /></a>
  <br />
  <sub>Top of the <a href="https://gj6khqpm6d-source.github.io/ssd-failure-prediction-ml/reports/monthly/2019-11/report.html">November 2019 report</a> (one month only). The fleet-wide 5% recall is dominated by MC1, whose failures rarely show in SMART; the system raises no ALARMs on four of the six drive models rather than guess.</sub>
</p>

## My contributions beyond the paper

1. **Lead-time analysis** — precision / recall against days of warning: how early can the alarm be trusted? Answer: about one day.
2. **SHAP failure-mode discovery** — clustering SHAP vectors of failed drives into distinct failure patterns per drive model.
3. **SMART visibility** — a simple measure, computable before any model, that predicts on which drive models prediction can work.
4. **One-command automation** — `python run.py --month 2019-11` trains, scores ~400K drives in about 5 minutes, explains, checks against tickets and writes an HTML report.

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
  experiment*.py               Threshold, window and rank-fusion experiments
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
