"""Retrain, recalibrate and re-evaluate the early-success model with an honest time split.

What is different from scripts/train_half_year_model.py
-------------------------------------------------------
1. Reliable data end. Review collection in Amazon Reviews 2023 tapers off in the last
   months (All Beauty: ~3,400 reviews in 2023-03, 354 in 2023-08, 30 in 2023-09).
   A product whose follow-up window falls in that taper looks "unsuccessful" only
   because its reviews were never collected. Labels are therefore only built when the
   whole follow-up window ends on or before a reliable end date, detected from the
   monthly review volume (see `reliable_end`).
2. More real positives. Products from the much larger Beauty_and_Personal_Care file
   can be added to training (same first-20 features, same labels) instead of
   synthetic SMOTE samples.
3. Calibration. class_weight="balanced" inflates probabilities. A Platt (sigmoid)
   calibrator is fitted on the most recent out-of-time validation window, so the
   score the app shows can be read as a probability. Brier score, Brier skill and
   expected calibration error (ECE) are reported on the test cohort.
4. Threshold-free evaluation. Average precision (PR-AUC), its lift over the base rate
   and ROC-AUC are reported with bootstrap intervals, next to precision/recall at the
   threshold chosen on validation data. ROC-AUC does not depend on the success rate,
   so it is the fair way to compare success definitions with different base rates.

Usage
-----
    python -m analysis.prepare_reviews data/All_Beauty.jsonl.gz
    python -m analysis.prepare_reviews data/Beauty_and_Personal_Care.jsonl.gz
    python -m scripts.retrain_calibrated
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
from math import sqrt

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from scripts.train_model import ALL_FEATURES, RESULTS, ROOT, SEED, classification_metrics, logistic_model, select_threshold
from src.review_features import REVIEW_COUNT

DAY_MS = 86_400_000
DATA = ROOT / "data"
VALIDATION_WINDOWS = 3
MIN_RECALL = 0.50
BOOTSTRAP = 1_000

LABELS = {
    # Teammate's six-month sustained goal.
    "half_year": {"days": 180, "min_reviews": 12, "min_stars": 4.0, "late_days": 90, "min_late_reviews": 3},
    # Proposal's one-year goal (24 = 75th percentile of the original training split).
    "annual": {"days": 365, "min_reviews": 24, "min_stars": 4.0, "late_days": None, "min_late_reviews": 0},
}


# --------------------------------------------------------------------------- data

def reliable_end(reviews: pd.DataFrame, ratio: float = 0.5) -> int:
    """Last day of the last month whose volume is at least `ratio` x the trailing 12-month median."""
    months = pd.to_datetime(reviews["timestamp"], unit="ms").dt.to_period("M").value_counts().sort_index()
    months = months.loc[months.index >= months.index[-1] - 60]
    trailing = months.rolling(12, min_periods=12).median().shift(1)
    ok = months >= ratio * trailing
    last_ok = ok[ok].index
    # Stop at the first month that fails after a run of healthy months.
    healthy_end = None
    for period in months.index[12:]:
        if ok.loc[period]:
            healthy_end = period
        else:
            break
    healthy_end = healthy_end or last_ok[-1]
    end = (healthy_end + 1).to_timestamp() - pd.Timedelta(milliseconds=1)
    return int(end.value // 1_000_000)


def build_products(reviews: pd.DataFrame, data_end: int, source: str) -> pd.DataFrame:
    """One row per parent product: first-20 features, cutoff, and every success label."""
    r = reviews.loc[reviews["timestamp"].to_numpy() <= data_end]
    # Integer product codes keep this fast on the 24M-review file.
    codes = r["parent_asin"].cat.codes.to_numpy().astype(np.int64)
    ts = r["timestamp"].to_numpy(np.int64)
    # Stable: by product, then timestamp; ties keep file order (same as the original pipeline).
    order = np.lexsort((ts, codes))
    codes, ts = codes[order], ts[order]
    all_ratings = r["rating"].to_numpy(float)[order]
    all_verified = r["verified_purchase"].to_numpy(float)[order]
    n_codes = len(r["parent_asin"].cat.categories)
    counts = np.bincount(codes, minlength=n_codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rank = np.arange(len(codes)) - starts[codes]
    keep = np.flatnonzero(counts >= REVIEW_COUNT)

    first20 = starts[keep][:, None] + np.arange(REVIEW_COUNT)
    products = np.asarray(r["parent_asin"].cat.categories.astype(str))[keep]
    stamps = ts[first20]
    ratings = all_ratings[first20]
    verified = all_verified[first20]
    elapsed = (stamps - stamps[:, :1]) / DAY_MS
    gaps = np.diff(elapsed, axis=1)
    last = elapsed[:, -1:]
    f = pd.DataFrame({
        "early_rating_mean": ratings.mean(1),
        "days_to_20": elapsed[:, -1],
        "early_verified_share": verified.mean(1),
        "early_low_rating_share": (ratings <= 2).mean(1),
        "log_days_to_5": np.log1p(elapsed[:, 4]),
        "log_last_5_span": np.log1p(elapsed[:, -1] - elapsed[:, -5]),
        "log_last_10_span": np.log1p(elapsed[:, -1] - elapsed[:, -10]),
        "log_gap_median": np.log1p(np.median(gaps, axis=1)),
        "log_gap_max": np.log1p(gaps.max(1)),
        "reviews_in_last_30_days": ((last - elapsed) <= 30).sum(1).astype(float),
        "cutoff": stamps[:, -1],
    }, index=pd.Index(products, name="parent_asin"))
    f["source"] = source

    cutoff_by_code = np.zeros(n_codes, dtype=np.int64)
    cutoff_by_code[keep] = stamps[:, -1]
    later = (rank >= REVIEW_COUNT) & (counts[codes] >= REVIEW_COUNT)
    later_codes = codes[later]
    delta = ts[later] - cutoff_by_code[later_codes]
    later_ratings = all_ratings[later]
    for name, rule in LABELS.items():
        window = rule["days"] * DAY_MS
        inside = (delta > 0) & (delta <= window)  # reviews tied with the 20th are excluded, as before
        n = np.bincount(later_codes[inside], minlength=n_codes)[keep]
        stars = np.bincount(later_codes[inside], weights=later_ratings[inside], minlength=n_codes)[keep]
        ok = (n >= rule["min_reviews"]) & (n > 0) & (stars >= rule["min_stars"] * n)
        if rule["late_days"]:
            late = inside & (delta > rule["late_days"] * DAY_MS)
            ok &= np.bincount(later_codes[late], minlength=n_codes)[keep] >= rule["min_late_reviews"]
        mature = f["cutoff"].to_numpy() + window <= data_end
        f[name] = np.where(mature, ok.astype(int), -1)  # -1 = outcome not observable yet
    return f


def load_category(name: str) -> tuple[pd.DataFrame, dict]:
    path = DATA / f"{name}.reviews.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m analysis.prepare_reviews data/{name}.jsonl.gz")
    reviews = pd.read_parquet(path)
    raw_end = int(reviews["timestamp"].max())
    end = reliable_end(reviews)
    products = build_products(reviews, end, name)
    info = {
        "reviews": len(reviews),
        "raw_last_review_utc": str(pd.Timestamp(raw_end, unit="ms", tz="UTC")),
        "reliable_end_utc": str(pd.Timestamp(end, unit="ms", tz="UTC")),
        "products_with_20_reviews": len(products),
    }
    return products, info


# ------------------------------------------------------------------------- models

def candidates():
    trees = {"max_leaf_nodes": [15, 31], "min_samples_leaf": [40, 100], "learning_rate": [0.05]}
    return [
        ("logistic_balanced", logistic_model(ALL_FEATURES), {"logisticregression__C": [0.03, 0.3, 3]}),
        ("gradient_boosting_balanced", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED), trees),
        ("gradient_boosting_unweighted", HistGradientBoostingClassifier(random_state=SEED), trees),
    ]


def platt(scores, labels):
    """Sigmoid calibration on the logit of the raw score (Platt scaling)."""
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    model = LogisticRegression(C=1e6, max_iter=1_000)
    model.fit(np.log(clipped / (1 - clipped)).reshape(-1, 1), labels)
    return model


def apply_platt(model, scores):
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return model.predict_proba(np.log(clipped / (1 - clipped)).reshape(-1, 1))[:, 1]


def expected_calibration_error(labels, probs, bins=10):
    """Equal-count bins so the sparse top of the score range still has data."""
    order = np.argsort(probs)
    error = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            error += len(chunk) * abs(probs[chunk].mean() - labels[chunk].mean())
    return error / len(labels)


def reliability_table(labels, probs, bins=10):
    order = np.argsort(probs)
    return [{"mean_predicted": float(probs[c].mean()), "observed_rate": float(labels[c].mean()), "products": int(len(c))}
            for c in np.array_split(order, bins) if len(c)]


def wilson(successes, count):
    if count == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = successes / count
    factor = 1 + z ** 2 / count
    center = (p + z ** 2 / (2 * count)) / factor
    spread = z * sqrt(p * (1 - p) / count + z ** 2 / (4 * count ** 2)) / factor
    return [max(0.0, center - spread), min(1.0, center + spread)]


def precision_at_recall(labels, scores, recall_target):
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(precision[recall >= recall_target].max())


def evaluate(labels, probs, threshold, rng):
    labels = np.asarray(labels)
    base = labels.mean()
    ap = average_precision_score(labels, probs)
    boot_ap, boot_auc = [], []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(labels), len(labels))
        if 0 < labels[idx].sum() < len(idx):
            boot_ap.append(average_precision_score(labels[idx], probs[idx]))
            boot_auc.append(roc_auc_score(labels[idx], probs[idx]))
    predictions = probs >= threshold
    metrics = classification_metrics(labels, predictions)
    tp = metrics["confusion_matrix"]["tp"]
    brier = brier_score_loss(labels, probs)
    return {
        "products": int(len(labels)),
        "positives": int(labels.sum()),
        "success_rate": float(base),
        "average_precision": float(ap),
        "average_precision_95": [float(np.percentile(boot_ap, 2.5)), float(np.percentile(boot_ap, 97.5))],
        "ap_lift_over_base_rate": float(ap / base),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "roc_auc_95": [float(np.percentile(boot_auc, 2.5)), float(np.percentile(boot_auc, 97.5))],
        "precision_at_recall_30": precision_at_recall(labels, probs, 0.3),
        "precision_at_recall_50": precision_at_recall(labels, probs, 0.5),
        "brier": float(brier),
        "brier_skill_vs_base_rate": float(1 - brier / (base * (1 - base))),
        "ece": float(expected_calibration_error(labels, probs)),
        "mean_predicted_probability": float(probs.mean()),
        "at_threshold": {**metrics,
                         "predicted_positive": int(predictions.sum()),
                         "precision_95": wilson(tp, int(predictions.sum())),
                         "recall_95": wilson(tp, int(labels.sum()))},
        "reliability": reliability_table(labels, probs),
    }


# ----------------------------------------------------------------------- pipeline

def time_split(products, label, test_end):
    """Test cohort = one year of cutoffs whose outcome matures by test_end. Everything earlier is training."""
    window = LABELS[label]["days"] * DAY_MS
    test_hi = test_end - window
    test_lo = test_hi - 365 * DAY_MS
    known = products.loc[products[label].ge(0)]
    test = known.loc[known["cutoff"].gt(test_lo) & known["cutoff"].le(test_hi)]
    # Only products whose outcome was observable before the first test cutoff.
    train = known.loc[known["cutoff"] + window <= test_lo]
    windows = []
    anchor = test_lo - window
    for k in reversed(range(VALIDATION_WINDOWS)):
        hi = anchor - k * 365 * DAY_MS
        lo = hi - 365 * DAY_MS
        fit = train.loc[train["cutoff"] + window < lo]
        valid = train.loc[train["cutoff"].ge(lo) & train["cutoff"].lt(hi)]
        windows.append((fit, valid))
    return train, test, windows, (test_lo, test_hi)


def run(name, label, train_products, test_sets, test_end, rng, output_dir=None):
    print(f"\n=== {name} [{label}]", flush=True)
    train, _, windows, (test_lo, test_hi) = time_split(train_products, label, test_end)
    for fit, valid in windows:
        if fit[label].nunique() < 2 or valid[label].nunique() < 2:
            raise ValueError(f"{name}: a validation window lacks one class.")

    # 1) Model selection: pooled out-of-time average precision across rolling windows.
    best = None
    for model_name, estimator, grid in candidates():
        for params in ParameterGrid(grid):
            est = clone(estimator).set_params(**params)
            per_window, pooled_scores, pooled_labels = [], [], []
            for fit, valid in windows:
                scores = clone(est).fit(fit[ALL_FEATURES], fit[label]).predict_proba(valid[ALL_FEATURES])[:, 1]
                per_window.append(average_precision_score(valid[label], scores) / valid[label].mean())
                pooled_scores.append(scores)
                pooled_labels.append(valid[label].to_numpy())
            # Mean AP lift so windows with different success rates count equally.
            objective = float(np.mean(per_window))
            if best is None or objective > best["objective"]:
                best = {"objective": objective, "model": model_name, "params": params, "estimator": est,
                        "window_ap_lift": per_window, "last_scores": pooled_scores[-1], "last_labels": pooled_labels[-1]}
    print(f"  selected {best['model']} {best['params']} (mean window AP lift {best['objective']:.2f})", flush=True)

    # 2) Calibration + threshold on the most recent validation window (closest to the test period).
    calibrator = platt(best["last_scores"], best["last_labels"])
    calibrated_valid = apply_platt(calibrator, best["last_scores"])
    n = len(calibrated_valid)
    threshold, _ = select_threshold(best["last_labels"], calibrated_valid, [(None, np.arange(n))], MIN_RECALL)

    # 2b) Per-category calibrators: categories have very different success rates (prior shift),
    #     so a calibrator fitted on the pooled window over-predicts for the smaller category.
    last_valid = windows[-1][1]
    per_source = {}
    for source in last_valid["source"].unique():
        rows = (last_valid["source"] == source).to_numpy()
        if best["last_labels"][rows].sum() >= 15:
            cal = platt(best["last_scores"][rows], best["last_labels"][rows])
            cal_scores = apply_platt(cal, best["last_scores"][rows])
            thr, _ = select_threshold(best["last_labels"][rows], cal_scores, [(None, np.arange(rows.sum()))], MIN_RECALL)
            per_source[source] = (cal, float(thr))

    # 3) Final fit on every product whose outcome was known before the test cohort starts.
    model = clone(best["estimator"]).fit(train[ALL_FEATURES], train[label])

    # Reference: the teammate's retained setup (balanced logistic regression, C=0.3, threshold chosen
    # for max precision at >=50% recall on pooled validation windows, no calibration) on this split.
    reference = logistic_model(ALL_FEATURES).set_params(logisticregression__C=0.3)
    ref_scores = [clone(reference).fit(f[ALL_FEATURES], f[label]).predict_proba(v[ALL_FEATURES])[:, 1] for f, v in windows]
    ref_labels = np.concatenate([v[label].to_numpy() for _, v in windows])
    sizes = np.cumsum([0, *map(len, ref_scores)])
    ref_threshold, _ = select_threshold(ref_labels, np.concatenate(ref_scores),
                                        [(None, np.arange(a, b)) for a, b in zip(sizes[:-1], sizes[1:])], MIN_RECALL)
    reference = reference.fit(train[ALL_FEATURES], train[label])

    report = {
        "label": label, "success_rule": LABELS[label],
        "train_products": len(train), "train_positives": int(train[label].sum()),
        "train_sources": train["source"].value_counts().to_dict(),
        "test_cutoffs_utc": [str(pd.Timestamp(test_lo, unit="ms", tz="UTC")), str(pd.Timestamp(test_hi, unit="ms", tz="UTC"))],
        "validation_windows": [{"fit": len(f), "valid": len(v), "valid_success_rate": float(v[label].mean())} for f, v in windows],
        "selected_model": best["model"], "parameters": best["params"],
        "window_ap_lift": best["window_ap_lift"],
        "threshold_calibrated": float(threshold), "tests": {},
    }
    for test_name, test_products in test_sets.items():
        _, test, _, _ = time_split(test_products, label, test_end)
        raw = model.predict_proba(test[ALL_FEATURES])[:, 1]
        probs = apply_platt(calibrator, raw)
        result = evaluate(test[label].to_numpy(), probs, threshold, rng)
        result["uncalibrated_brier"] = float(brier_score_loss(test[label], raw))
        result["uncalibrated_ece"] = float(expected_calibration_error(test[label].to_numpy(), raw))
        t = result["at_threshold"]
        print(f"  test {test_name}: n={result['products']:,} pos={result['positives']:,} rate={result['success_rate']:.1%} "
              f"AP={result['average_precision']:.3f} (lift {result['ap_lift_over_base_rate']:.2f}) AUC={result['roc_auc']:.3f} "
              f"P@thr={t['positive_precision']:.1%} R@thr={t['positive_recall']:.1%} ECE={result['ece']:.3f} "
              f"(raw {result['uncalibrated_ece']:.3f})", flush=True)
        if test_name in per_source and len(per_source) > 1:
            cal, thr = per_source[test_name]
            result["category_calibrated"] = evaluate(test[label].to_numpy(), apply_platt(cal, raw), thr, rng)
            result["category_calibrated"]["threshold"] = thr
        ref_raw = reference.predict_proba(test[ALL_FEATURES])[:, 1]
        result["teammate_setup_reference"] = evaluate(test[label].to_numpy(), ref_raw, ref_threshold, rng)
        result["teammate_setup_reference"]["threshold"] = float(ref_threshold)
        report["tests"][test_name] = result
        if "category_calibrated" in result:
            c = result["category_calibrated"]
            print(f"    category-calibrated: P@thr={c['at_threshold']['positive_precision']:.1%} "
                  f"R@thr={c['at_threshold']['positive_recall']:.1%} ECE={c['ece']:.3f} brier_skill={c['brier_skill_vs_base_rate']:.3f}")
        ref = result["teammate_setup_reference"]
        print(f"    teammate setup (LR C=0.3, uncalibrated): AP={ref['average_precision']:.3f} AUC={ref['roc_auc']:.3f} "
              f"P@thr={ref['at_threshold']['positive_precision']:.1%} R@thr={ref['at_threshold']['positive_recall']:.1%} "
              f"ECE={ref['ece']:.3f}", flush=True)

    if output_dir is not None:
        path = output_dir / f"{name}_{label}_model.joblib"
        joblib.dump({"estimator": model, "calibrator": calibrator, "threshold": float(threshold),
                     "category_calibrators": {k: {"calibrator": c, "threshold": t} for k, (c, t) in per_source.items()},
                     "input_columns": ALL_FEATURES, "label": label, "success_rule": LABELS[label]}, path, compress=3)
        report["model_file"] = path.name
        report["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "retrain")
    parser.add_argument("--skip-large", action="store_true", help="Only use All_Beauty.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    beauty, beauty_info = load_category("All_Beauty")
    data = {"All_Beauty": beauty_info}
    print("All_Beauty:", beauty_info, flush=True)
    sets = {"All_Beauty": beauty}
    if not args.skip_large:
        bpc, bpc_info = load_category("Beauty_and_Personal_Care")
        data["Beauty_and_Personal_Care"] = bpc_info
        print("Beauty_and_Personal_Care:", bpc_info, flush=True)
        overlap = beauty.index.intersection(bpc.index)
        bpc = bpc.drop(overlap)
        data["overlapping_products_dropped_from_large"] = len(overlap)
        sets["Beauty_and_Personal_Care"] = bpc

    # Both categories are cut at the earlier of the two reliable ends, so test periods line up.
    test_end = min(pd.Timestamp(v["reliable_end_utc"]).value // 1_000_000 for v in data.values() if isinstance(v, dict))
    data["common_reliable_end_utc"] = str(pd.Timestamp(test_end, unit="ms", tz="UTC"))

    reports = {"data": data, "scikit_learn_version": sklearn.__version__, "experiments": {}}
    for label in LABELS:
        reports["experiments"][f"all_beauty_only_{label}"] = run(
            "all_beauty_only", label, beauty, {"All_Beauty": beauty}, test_end, rng, args.output_dir)
        if not args.skip_large:
            combined = pd.concat([beauty, sets["Beauty_and_Personal_Care"]])
            reports["experiments"][f"combined_{label}"] = run(
                "combined", label, combined, sets, test_end, rng, args.output_dir)

    # Definition comparison on the SAME products: the annual test cohort, scored under both labels.
    reports["definition_comparison"] = compare_definitions(sets, test_end, rng)

    out = args.output_dir / "retrain_metrics.json"
    out.write_text(json.dumps(reports, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"\nSaved {out}", flush=True)


def compare_definitions(sets, test_end, rng):
    """Train and test both labels on identical products and dates; compare ranking quality."""
    print("\n=== definition comparison (same products, same dates)", flush=True)
    combined = pd.concat(sets.values())
    # Products whose annual outcome is known; both labels are then known too.
    both = combined.loc[combined["annual"].ge(0) & combined["half_year"].ge(0)]
    window = LABELS["annual"]["days"] * DAY_MS
    test_hi = test_end - window
    test_lo = test_hi - 365 * DAY_MS
    train = both.loc[both["cutoff"] + window <= test_lo]
    results = {}
    for test_name, products in sets.items():
        test = both.loc[both["cutoff"].gt(test_lo) & both["cutoff"].le(test_hi) & both["source"].eq(test_name)]
        results[test_name] = {}
        for label in LABELS:
            est = logistic_model(ALL_FEATURES).set_params(logisticregression__C=0.3)
            raw = est.fit(train[ALL_FEATURES], train[label]).predict_proba(test[ALL_FEATURES])[:, 1]
            y = test[label].to_numpy()
            # Balanced accuracy at the score that reaches 50% recall on the test cohort itself:
            # a ranking diagnostic, not a deployable threshold.
            order = np.sort(raw[y == 1])[::-1]
            cut = order[int(np.ceil(0.5 * len(order))) - 1]
            m = classification_metrics(y, raw >= cut)
            boot = []
            for _ in range(BOOTSTRAP):
                idx = rng.integers(0, len(y), len(y))
                if 0 < y[idx].sum() < len(idx):
                    boot.append(roc_auc_score(y[idx], raw[idx]))
            results[test_name][label] = {
                "products": int(len(y)), "positives": int(y.sum()), "success_rate": float(y.mean()),
                "roc_auc": float(roc_auc_score(y, raw)),
                "roc_auc_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "average_precision": float(average_precision_score(y, raw)),
                "ap_lift_over_base_rate": float(average_precision_score(y, raw) / y.mean()),
                "precision_at_recall_50": precision_at_recall(y, raw, 0.5),
                "balanced_accuracy_at_recall_50": m["balanced_accuracy"],
            }
            r = results[test_name][label]
            print(f"  {test_name} {label}: n={r['products']:,} rate={r['success_rate']:.1%} AUC={r['roc_auc']:.3f} "
                  f"AP lift={r['ap_lift_over_base_rate']:.2f} P@R50={r['precision_at_recall_50']:.1%}", flush=True)
    return {"train_products": len(train), "test_cutoffs_utc": [str(pd.Timestamp(test_lo, unit="ms", tz="UTC")),
            str(pd.Timestamp(test_hi, unit="ms", tz="UTC"))], "model": "logistic_balanced C=0.3", "results": results}


if __name__ == "__main__":
    main()
