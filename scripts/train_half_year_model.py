"""Train the six-month All Beauty model and evaluate it on newer products."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from scripts.train_model import ALL_FEATURES, RESULTS, ROOT, candidate_models, classification_metrics, select_threshold
from src.review_features import REVIEW_COUNT, SECONDS_PER_DAY, summarize_reviews


DAY_MS = SECONDS_PER_DAY * 1_000
FOLLOWUP_DAYS = 180
MIN_RECALL = 0.50
VALIDATION_WINDOWS = 4


def load_products(reviews_path):
    """Build early features and six-month labels from deduplicated raw reviews."""
    by_product = defaultdict(list)
    seen = set()
    dataset_end = 0
    with gzip.open(reviews_path, "rt", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            timestamp = record["timestamp"]
            dataset_end = max(dataset_end, timestamp)
            by_product[record["parent_asin"]].append((timestamp, record["rating"], record["verified_purchase"]))

    rows = {}
    for product, records in sorted(by_product.items()):
        if len(records) < REVIEW_COUNT:
            continue
        records.sort(key=lambda record: record[0])
        cutoff = records[REVIEW_COUNT - 1][0]
        outcome_end = cutoff + FOLLOWUP_DAYS * DAY_MS
        if outcome_end > dataset_end:
            continue
        dates, ratings, verified = np.asarray(records[:REVIEW_COUNT]).T
        early = summarize_reviews((dates - dates[0]) / DAY_MS, ratings, verified)
        followup = [(timestamp, stars) for timestamp, stars, _ in records[REVIEW_COUNT:]
                    if cutoff < timestamp <= outcome_end]
        success = (
            len(followup) >= 12
            and sum(timestamp > cutoff + 90 * DAY_MS for timestamp, _ in followup) >= 3
            and sum(stars for _, stars in followup) >= 4.0 * len(followup)
        )
        rows[product] = {**early, "cutoff": cutoff, "is_successful": int(success)}
    return pd.DataFrame.from_dict(rows, orient="index"), dataset_end


def time_windows(train, train_end):
    """Use full-year validation windows and allow earlier labels to mature."""
    anchor = pd.Timestamp(train_end, unit="ms", tz="UTC")
    windows = []
    for years_ago in reversed(range(VALIDATION_WINDOWS)):
        start = anchor - pd.DateOffset(years=years_ago + 1)
        end = anchor - pd.DateOffset(years=years_ago)
        start_ms, end_ms = start.value // 1_000_000, end.value // 1_000_000
        fit = train.loc[train["cutoff"] + FOLLOWUP_DAYS * DAY_MS < start_ms]
        validation = train.loc[train["cutoff"].ge(start_ms) & train["cutoff"].lt(end_ms)]
        if fit["is_successful"].nunique() != 2 or validation["is_successful"].nunique() != 2:
            raise ValueError(f"The validation window starting {start.date()} requires both classes.")
        windows.append((fit, validation))
    return windows


def fit_model(estimator, data, half_life_years):
    fit_options = {}
    if half_life_years is not None:
        age_years = (data["cutoff"].max() - data["cutoff"].to_numpy()) / (365 * DAY_MS)
        weights = np.exp2(-age_years / half_life_years)
        weights /= weights.mean()
        keyword = "logisticregression__sample_weight" if isinstance(estimator, Pipeline) else "sample_weight"
        fit_options[keyword] = weights
    return clone(estimator).fit(data[ALL_FEATURES], data["is_successful"], **fit_options)


def choose_model(windows):
    labels = np.concatenate([validation["is_successful"].to_numpy() for _, validation in windows])
    sizes = np.cumsum([0, *[len(validation) for _, validation in windows]])
    score_groups = [(None, slice(start, end)) for start, end in zip(sizes[:-1], sizes[1:])]
    best = None
    for name, columns, estimator, grid in candidate_models():
        if columns != ALL_FEATURES:
            continue
        print(f"Validating {name} across {len(windows)} historical windows...", flush=True)
        for parameters in ParameterGrid(grid):
            estimator.set_params(**parameters)
            for half_life in (None, 1, 2):
                scores = np.concatenate([
                    fit_model(estimator, fit, half_life).predict_proba(validation[ALL_FEATURES])[:, 1]
                    for fit, validation in windows
                ])
                threshold, min_fold_recall = select_threshold(labels, scores, score_groups, MIN_RECALL)
                predictions = scores >= threshold
                metrics = classification_metrics(labels, predictions)
                objective = (metrics["positive_precision"], metrics["positive_recall"])
                if best is None or objective > best[0]:
                    best = (objective, clone(estimator), {
                        "model": name, "parameters": parameters, "recency_half_life_years": half_life,
                        "threshold": threshold, "min_window_recall": min_fold_recall, "metrics": metrics,
                        "window_metrics": [classification_metrics(labels[group], predictions[group]) for _, group in score_groups],
                    })
    _, estimator, selection = best
    return estimator, selection


def proportion_interval(successes, count):
    if count == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / count
    factor = 1 + z ** 2 / count
    center = (proportion + z ** 2 / (2 * count)) / factor
    spread = z * sqrt(proportion * (1 - proportion) / count + z ** 2 / (4 * count ** 2)) / factor
    return [max(0.0, center - spread), min(1.0, center + spread)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=ROOT / "data" / "All_Beauty.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    print("Rebuilding six-month labels and first-20 review features...", flush=True)
    products, dataset_end = load_products(args.reviews)
    # The previous tests covered products with 365 full days of follow-up.
    # Use the newer six-month-eligible products for this evaluation.
    test_cutoff = dataset_end - 365 * DAY_MS
    train_end = test_cutoff - FOLLOWUP_DAYS * DAY_MS
    train = products.loc[products["cutoff"].lt(train_end)]
    test = products.loc[products["cutoff"].gt(test_cutoff)]
    if test.empty:
        raise ValueError("No newer products have 180 days of follow-up.")
    print(f"Training on {len(train):,} products. Reserved {len(test):,} newer products.", flush=True)

    windows = time_windows(train, train_end)
    estimator, selection = choose_model(windows)
    model = fit_model(estimator, train, selection["recency_half_life_years"])
    threshold = selection["threshold"]
    print(f"Selected {selection['model']} at threshold {threshold:.4f} before test scoring.", flush=True)
    predictions = model.predict_proba(test[ALL_FEATURES])[:, 1] >= threshold
    metrics = classification_metrics(test["is_successful"], predictions)
    positives = int(test["is_successful"].sum())
    if not positives:
        raise ValueError("There are no positive products in the reserved test period.")
    true_positives = metrics["confusion_matrix"]["tp"]
    predicted_positive = int(predictions.sum())
    report = {
        "category": "All Beauty",
        "success_rule": {"days": FOLLOWUP_DAYS, "reviews": 12, "average_stars": 4.0, "reviews_in_days_91_to_180": 3},
        "input_columns": ALL_FEATURES,
        "target_recall": MIN_RECALL,
        "train_products": len(train),
        "validation_windows": [{"train_products": len(fit), "products": len(valid),
                                "first_cutoff_utc": str(pd.Timestamp(valid["cutoff"].min(), unit="ms", tz="UTC")),
                                "last_cutoff_utc": str(pd.Timestamp(valid["cutoff"].max(), unit="ms", tz="UTC"))}
                               for fit, valid in windows],
        "selection": selection,
        "test": {
            "products": len(test), "positives": positives, "predicted_positive": predicted_positive,
            "first_cutoff_utc": str(pd.Timestamp(test["cutoff"].min(), unit="ms", tz="UTC")),
            "last_cutoff_utc": str(pd.Timestamp(test["cutoff"].max(), unit="ms", tz="UTC")),
            "precision_95_interval": proportion_interval(true_positives, predicted_positive),
            "recall_95_interval": proportion_interval(true_positives, positives),
            **metrics,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "all_beauty_half_year_model.joblib"
    report_path = args.output_dir / "all_beauty_half_year_metrics.json"
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staged_model = Path(temporary) / model_path.name
        staged_report = Path(temporary) / report_path.name
        joblib.dump({"estimator": model, "threshold": threshold, "input_columns": ALL_FEATURES}, staged_model, compress=3)
        with staged_model.open("rb") as stream:
            report["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_model.replace(model_path)
        staged_report.replace(report_path)
    print(f"Test precision: {metrics['positive_precision']:.2%}, recall: {metrics['positive_recall']:.2%}.", flush=True)
    print(f"Saved {model_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
