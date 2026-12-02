# Retraining and recalibration (Dec 2, 2026)

Follow-up to `Review_Outlook_Training_Record_2026-11-30.docx`. Everything here is reproducible with
the commands at the bottom; raw numbers are in `results/retrain/retrain_metrics.json` and
`results/retrain_log.txt`.

## TL;DR

1. **The low "fresh test" precision (19.23%) was mostly a data problem, not a model problem.**
   Amazon Reviews 2023 stops collecting reviews after March 2023 (monthly volume drops ~90%
   by August). The 206-product test cohort (cutoffs Sep 2022 – Mar 2023) had its six-month
   follow-up window inside that gap, so successful products looked unsuccessful
   (the 2023Q1 cohort shows **0%** success). Labels are now only built when the whole
   follow-up window ends by **2023-03-31**.
2. **SMOTE could not help, and that is expected.** With class-weighted logistic regression,
   SMOTE / oversampling only moves scores around the threshold; it adds no new information,
   so the ranking (AUC) stays the same. The real "not enough YES" issue was **statistical
   noise in the test set** (10 positives → precision CI 8.5%–37.9%).
3. **More real YES samples instead of synthetic ones:** the same pipeline now also reads
   `Beauty_and_Personal_Care` (23.7M reviews, 149k products with ≥20 reviews, 0 overlap
   with All Beauty). On the same six-month split, training positives go from 917 to 28,026, and
   that category gives a test cohort with 3,761 positives (tight intervals).
4. **Calibration.** `class_weight="balanced"` makes scores look like probabilities but they are
   not: the previous setup had ECE 0.17–0.27 and a **negative Brier skill** (worse than always
   predicting the base rate). Platt calibration on the latest out-of-time window brings ECE
   to **0.013** on the All Beauty test cohort, so the app can show "~40% chance" honestly.
5. **Result on an honest All Beauty six-month test (570 products, 39 successes):**
   precision **46.3%** at recall **48.7%** (previous setup on the same cohort: 36.8% / 53.8%),
   AUC 0.895. With only 39 positives the precision interval is still wide (32%–61%).
6. **Success definition:** six months is a reasonable switch, but **not because it is easier to
   predict.** On identical products the two definitions rank equally well (AUC 0.877 vs 0.871;
   0.861 vs 0.862). The higher precision of the six-month label comes from its higher success
   rate. The real benefit is practical: outcomes are known after 180 days instead of 365, so
   the model can learn from more recent products.
7. **Bug fix:** `results/all_beauty_model.joblib` in commit `07bc52d` was corrupted (it went
   through a text conversion; `joblib.load` fails), so the app's Predict page could not load
   it. It was regenerated with identical metrics (separate commit).

## What was wrong with the previous evaluation

![Review volume](images/retrain/review_volume.png)

Both categories collapse after March 2023: this is the end of the crawl, not the market.
`scripts/retrain_calibrated.py::reliable_end` detects it automatically (last month with at
least 50% of the trailing-12-month median volume) → All Beauty 2023-03-31, Beauty & Personal
Care 2023-04-30; both are cut at the earlier date.

![Success rate by cohort](images/retrain/success_rate_by_cohort.png)

Two separate effects show up here:

- **Collection gap (artifact):** cohorts whose follow-up window reaches past March 2023 drop
  sharply (All Beauty 6% → 0%, Beauty & Personal Care 21% → 11%).
- **Real drift (not an artifact):** All Beauty's success rate falls from ~25% (2019) to ~6–8%
  (2022), and so does its review volume, while Beauty & Personal Care stays around 16–25%.
  The legacy "All Beauty" category is drying up. A threshold tuned on years where ~17% of
  products succeed will show lower precision on a cohort where 6% succeed, even if the model
  ranks products just as well. This is why the report adds threshold-free metrics.

## What changed

| Area | Before | Now |
|---|---|---|
| Label maturity | follow-up window may end in the collection gap | window must end by the reliable end (2023-03-31) |
| Test cohort | 206 products, 10 successes | All Beauty 570 / 39 (six-month), 845 / 61 (annual); Beauty & Personal Care ~19k / 3–4k |
| Training data | All Beauty only (917 six-month positives) | optional + Beauty & Personal Care (28,026 positives) |
| Model selection | precision at a threshold, pooled windows | mean average-precision lift over 3 rolling yearly windows (threshold-free, less noisy) |
| Candidates | balanced LR, balanced HGB | + regularized HGB (`min_samples_leaf` 40/100), unweighted HGB |
| Probabilities | raw balanced-weight scores | Platt calibration on the latest validation window, per category |
| Threshold | max precision s.t. recall ≥ 50% | same rule, applied to calibrated scores on the latest window |
| Metrics | precision/recall at threshold | + AUC, AP, AP lift, Brier skill, ECE, reliability, bootstrap CIs |

Splits (no leakage): the test cohort is one year of products whose outcome ends by
2023-03-31. Training only uses products whose outcome was already known before the first
test cutoff. The three validation windows are the three years before that, each fitted on
products whose outcome had matured before the window started.

## Results

### Six-month goal, All Beauty test cohort
Cutoffs 2021-10-03 → 2022-10-02, 570 products, 39 successes (6.8%).

| Model | AUC (95% CI) | Avg. precision | Precision @ thr (95% CI) | Recall @ thr | ECE | Brier skill |
|---|---|---|---|---|---|---|
| Previous setup (balanced LR C=0.3, uncalibrated), All Beauty data | 0.888 (0.84–0.93) | 0.399 | 36.8% (26–50%) | 53.8% | 0.171 | −0.65 |
| Retrained HGB + calibration, All Beauty data | 0.884 (0.83–0.93) | **0.439** | **46.3%** (32–61%) | 48.7% | 0.014 | 0.226 |
| **Retrained HGB, All Beauty + B&PC data, All Beauty calibrator** | **0.895** (0.85–0.94) | 0.416 | **46.3%** (32–61%) | 48.7% | **0.013** | 0.224 |

Reading it honestly: ranking quality (AUC) is about the same for every model, around
0.88–0.90. The gains are in **calibration** and in where the threshold lands. The precision
gain of +9.5 points is consistent but **not statistically significant** with 39 positives.

![Calibration](images/retrain/calibration_all_beauty.png)

Both curves are on the same 570 products, from models trained on All Beauty + B&PC data (the orange curve is the
previous setup trained on that data, hence ECE 0.214 here vs 0.171 in the table). The previous setup predicts
0.6–0.85 for groups of products where only 15–35% succeed. After calibration, predicted and observed rates line up.

### Six-month goal, Beauty & Personal Care test cohort (large sample, tight intervals)
19,579 products, 3,761 successes (19.2%).

| Model | AUC (95% CI) | Avg. precision | Precision @ thr | Recall @ thr | ECE |
|---|---|---|---|---|---|
| Previous setup (balanced LR C=0.3) | 0.852 (0.846–0.858) | 0.560 | 57.9% | 48.4% | 0.183 |
| Retrained HGB + calibration | **0.861** (0.855–0.867) | **0.583** | **65.3%** | 37.4% | **0.007** |

With enough positives, the retrained model is measurably better at ranking (the AUC intervals
do not overlap). Its threshold lands at 37% recall instead of the 50% target because the
latest validation window had a higher success rate (24%) than the test year (19%). If the
team wants 50% recall exactly, lower the threshold. The calibrated probability also lets the
app show a chance instead of a hard Yes/No.

### Annual goal (for reference)
All Beauty test: cutoffs 2021-04 → 2022-03, 845 products, 61 successes (7.2%).

| Model | AUC | Avg. precision | Precision @ thr | Recall @ thr | ECE |
|---|---|---|---|---|---|
| Previous setup (balanced LR C=0.3) | 0.865 | 0.407 | 27.1% | 57.4% | 0.222 |
| Retrained HGB, All Beauty data | 0.860 | 0.357 | 27.5% | 54.1% | 0.055 |
| Retrained HGB, + B&PC data, All Beauty calibrator | **0.878** | 0.402 | **31.7%** | 52.5% | **0.039** |

### Which success definition? Same products, same dates, same model
Test cohort = annual test cohort above (both labels known for every product); balanced LR
C=0.3 trained on 86,162 products.

| Test set | Label | Success rate | AUC (95% CI) | AP lift over base rate | Precision @ 50% recall |
|---|---|---|---|---|---|
| All Beauty (845) | six-month | 8.6% | 0.877 (0.84–0.91) | 5.46× | 44.0% |
| All Beauty (845) | annual | 7.2% | 0.871 (0.83–0.91) | 5.62× | 34.4% |
| B&PC (19,274) | six-month | 17.4% | 0.861 (0.855–0.868) | 3.22× | 58.7% |
| B&PC (19,274) | annual | 15.7% | 0.862 (0.855–0.868) | 3.37× | 55.4% |

AUC and AP lift do not depend on how common success is, and they are **the same** for both
definitions. Precision is higher for six months mainly because more products count as
successful. **Recommendation: switch to six months for practical reasons** (labels mature
twice as fast, so we can train on more recent products and refresh sooner), and say in the
final report that this does not make products easier to predict.

## Which artifact to use

- **Recommended for the app (six-month goal):** `results/retrain/combined_half_year_model.joblib`
  with its All Beauty calibrator. It is trained on 107,722 products and shows a calibrated
  probability.
- `src/review_features.py` now has `predict_probability(bundle, inputs, category)` and
  `category_threshold(bundle, category)`. They apply the calibrator when a bundle has one, and
  fall back to the old raw-score behaviour for the existing bundles, so the current app keeps
  working unchanged.
- **The Predict page now uses this model.** `MODEL_PATH` points to the six-month bundle. The
  result card shows Yes/No (calibrated All Beauty threshold), the **estimated chance** (e.g.
  "68%", or "<1%"), and the goal text, which is read from the bundle. Pointing `MODEL_PATH`
  back to `results/all_beauty_model.joblib` restores the annual model and its wording, with no
  probability line. Checked in Streamlit with the real first 20 reviews of two All Beauty test
  products: B09PB2JZ1C → Yes, 68% (it did succeed); B07Y8531H7 → No, <1% (it did not).
- **Not changed yet:** the "Similar historical products" table and the Explore page still show
  365-day outcomes from `results/*_peer_products.csv`. Rebuilding those tables with 180-day
  outcomes is a follow-up.

## Remaining limitations

- The All Beauty test still has only 39 (six-month) or 61 (annual) successes, so its precision
  intervals are about ±15 points. The Beauty & Personal Care cohort is the reliable read on
  model quality.
- All Beauty is drifting downward. A threshold set on past years can be miscalibrated for the
  newest products, so retune it, or show the probability, when new data arrives.
- The data has no sales, only reviews. "Success" is still a review-based proxy.

## Reproduce

```bash
# raw files (sha256 for All_Beauty is in results/audit.json)
curl -L -o data/All_Beauty.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz
curl -L -o data/Beauty_and_Personal_Care.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Beauty_and_Personal_Care.jsonl.gz   # 3 GB

pip install -r requirements.txt pyarrow orjson     # pyarrow<18 if numpy<2
python -m analysis.prepare_reviews data/All_Beauty.jsonl.gz                 # ~10 s
python -m analysis.prepare_reviews data/Beauty_and_Personal_Care.jsonl.gz   # ~95 s, ~8 GB RAM
python -m scripts.retrain_calibrated            # ~5 min on a laptop; --skip-large for All Beauty only
python -m analysis.success_rate_by_cohort
python -m analysis.make_figures
```

Sanity checks done: the rebuilt features and annual labels match `results/product_features.csv`
exactly (5,709 products, 100% label agreement, max feature difference 5e-13), the dedup count
matches the proposal audit (7,275), and both original training scripts reproduce their
committed metrics (51.56% / 56.02% annual, 19.23% / 50.00% six-month).

Environment: Python 3.11, scikit-learn 1.7.2, pandas 2.2.3, NumPy 1.26.4, pyarrow 17.
