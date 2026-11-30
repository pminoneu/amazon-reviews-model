"""Train an All Beauty classifier that prioritizes precision with a recall floor."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.review_features import BASE_FEATURES, MODEL_PATH, PACE_FEATURES, REVIEW_COUNT, SECONDS_PER_DAY, summarize_reviews

RESULTS = ROOT / "results"
ALL_FEATURES = [*BASE_FEATURES, *PACE_FEATURES]
TARGET = "is_successful"
SEED = 42
CV_FOLDS = 5
# One-sided normal quantile used to allow for recall noise in each validation fold.
RECALL_MARGIN_Z = 1.645


def load_first_review_features(path: Path, cutoffs: pd.Series) -> pd.DataFrame:
    """Reconstruct the proposal's first 20 deduplicated reviews for each product."""
    cutoff_by_product = cutoffs.to_dict()
    products = defaultdict(list)
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            review = json.loads(line)
            product = review["parent_asin"]
            cutoff = cutoff_by_product.get(product)
            if cutoff is None or review["timestamp"] > cutoff:
                continue
            digest = hashlib.sha256(json.dumps(review, sort_keys=True).encode()).digest()
            if digest not in seen:
                seen.add(digest)
                products[product].append((review["timestamp"], review["rating"], review["verified_purchase"]))

    features = {}
    for product, cutoff in cutoff_by_product.items():
        early = sorted(products[product], key=lambda record: record[0])[:REVIEW_COUNT]
        if len(early) != REVIEW_COUNT or early[-1][0] != cutoff:
            raise ValueError(f"Raw first-20 reviews do not match the feature table for {product}.")
        dates, ratings, verified = np.asarray(early).T
        elapsed = (dates - dates[0]) / (1_000 * SECONDS_PER_DAY)
        features[product] = summarize_reviews(elapsed, ratings, verified)
    return pd.DataFrame.from_dict(features, orient="index")


def logistic_model(features):
    structured = ColumnTransformer([
        ("review_pace", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), ["days_to_20"]),
        ("review_stats", StandardScaler(), [name for name in features if name != "days_to_20"]),
    ])
    logistic = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1_000, random_state=SEED)
    return make_pipeline(structured, logistic)


def candidate_models():
    trees = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
    return [
        (
            "structured_logistic_regression",
            BASE_FEATURES,
            logistic_model(BASE_FEATURES),
            {"logisticregression__C": [1]},
        ),
        (
            "review_pace_logistic_regression",
            ALL_FEATURES,
            logistic_model(ALL_FEATURES),
            {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3, 10]},
        ),
        (
            "review_pace_gradient_boosting",
            ALL_FEATURES,
            trees,
            {"max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [20, 40]},
        ),
    ]


def select_threshold(labels, scores, folds, min_recall):
    """Maximize pooled precision with a sampling margin above the recall floor."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    positive_scores = [np.sort(scores[valid][labels[valid] == 1]) for _, valid in folds]
    required_counts = [required_true_positives(len(values), min_recall) for values in positive_scores]
    max_threshold = min(values[-required] for values, required in zip(positive_scores, required_counts))
    feasible = np.flatnonzero(thresholds <= max_threshold)
    selected = max(feasible, key=lambda index: (precision[index], recall[index]))
    threshold = float(thresholds[selected])
    return threshold, min(float(np.mean(values >= threshold)) for values in positive_scores)


def required_true_positives(positive_count, min_recall):
    margin = RECALL_MARGIN_Z * sqrt(positive_count * min_recall * (1 - min_recall))
    return min(positive_count, ceil(positive_count * min_recall + margin))


def classification_metrics(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "accuracy": accuracy_score(labels, predictions),
        "positive_precision": precision_score(labels, predictions, zero_division=0),
        "positive_recall": recall_score(labels, predictions, zero_division=0),
        "positive_f1": f1_score(labels, predictions, zero_division=0),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=RESULTS / "product_features.csv")
    parser.add_argument("--reviews", type=Path, default=ROOT / "data" / "All_Beauty.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--min-recall", type=float, default=0.50)
    args = parser.parse_args()
    if not 0 < args.min_recall <= 1:
        parser.error("--min-recall must be greater than 0 and at most 1.")

    products = pd.read_csv(args.features, usecols=["parent_asin", "split", TARGET, "cutoff_timestamp", *BASE_FEATURES])
    products = products.set_index("parent_asin")
    if products.index.hasnans or not products.index.is_unique:
        raise ValueError("The feature table must have exactly one row per parent product.")
    if set(products["split"]) != {"train", "test"}:
        raise ValueError("The feature table must contain the proposal's train and test rows.")
    early_features = load_first_review_features(args.reviews, products["cutoff_timestamp"]).reindex(products.index)
    np.testing.assert_allclose(early_features[BASE_FEATURES], products[BASE_FEATURES], rtol=0, atol=1e-9)
    products[PACE_FEATURES] = early_features[PACE_FEATURES]
    train = products.loc[products["split"].eq("train")]
    test = products.loc[products["split"].eq("test")]
    for subset in (train, test):
        if set(subset[TARGET]) != {0, 1}:
            raise ValueError("Both split partitions must contain positive and negative labels.")
    if train[TARGET].value_counts().min() < CV_FOLDS:
        raise ValueError(f"Each training class needs at least {CV_FOLDS} samples.")

    print(f"Training on {len(train):,} products with {len(test):,} held out.", flush=True)
    labels = train[TARGET].to_numpy()
    folds = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(train, labels))
    candidates = {}
    estimators = {}
    for name, features, pipeline, grid in candidate_models():
        print(f"Training {name}...", flush=True)
        options = []
        for parameters in ParameterGrid(grid):
            pipeline.set_params(**parameters)
            scores = cross_val_predict(pipeline, train[features], labels, cv=folds, method="predict_proba")[:, 1]
            threshold, minimum_fold_recall = select_threshold(labels, scores, folds, args.min_recall)
            options.append({
                "input_columns": features,
                "threshold": threshold,
                "min_fold_recall": minimum_fold_recall,
                "out_of_fold": classification_metrics(labels, scores >= threshold),
                "parameters": parameters,
            })
        selected = max(options, key=selection_score)
        candidates[name] = selected
        estimators[name] = pipeline.set_params(**selected["parameters"])
        print(f"  CV precision: {selected['out_of_fold']['positive_precision']:.4f}", flush=True)

    winner = max(candidates, key=lambda name: selection_score(candidates[name]))
    selected = candidates[winner]
    inputs = selected["input_columns"]
    model = estimators[winner].fit(train[inputs], labels)
    predictions = model.predict_proba(test[inputs])[:, 1] >= selected["threshold"]
    reference = logistic_model(BASE_FEATURES).fit(train[BASE_FEATURES], labels)
    reference_scores = reference.predict_proba(test[BASE_FEATURES])[:, 1]
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train), 1)), labels)
    baseline_predictions = baseline.predict(np.zeros((len(test), 1)))
    with args.features.open("rb") as feature_file:
        feature_hash = hashlib.file_digest(feature_file, "sha256").hexdigest()
    report = {
        "category": "All Beauty",
        "feature_table": args.features.name,
        "feature_table_sha256": feature_hash,
        "scikit_learn_version": sklearn.__version__,
        "split": {
            "train_products": len(train),
            "train_positive": int(train[TARGET].sum()),
            "test_products": len(test),
            "test_positive": int(test[TARGET].sum()),
        },
        "selection": {
            "metric": "positive_precision",
            "target_recall": args.min_recall,
            "recall_margin_z": RECALL_MARGIN_Z,
            "stratified_folds": CV_FOLDS,
            "seed": SEED,
        },
        "candidates": candidates,
        "selected_model": winner,
        "threshold": selected["threshold"],
        "test": classification_metrics(test[TARGET], predictions),
        "test_v1": classification_metrics(test[TARGET], reference_scores >= 0.5),
        "test_v1_retuned": classification_metrics(
            test[TARGET], reference_scores >= candidates["structured_logistic_regression"]["threshold"]
        ),
        "test_majority_baseline": classification_metrics(test[TARGET], baseline_predictions),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / MODEL_PATH.name
    report_path = args.output_dir / "all_beauty_model_metrics.json"
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staged_model = Path(temporary) / model_path.name
        staged_report = Path(temporary) / report_path.name
        joblib.dump({"estimator": model, "threshold": selected["threshold"], "input_columns": inputs}, staged_model, compress=3)
        with staged_model.open("rb") as model_file:
            report["model_sha256"] = hashlib.file_digest(model_file, "sha256").hexdigest()
        staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_model.replace(model_path)
        staged_report.replace(report_path)

    print(f"Selected {winner}. Test precision: {report['test']['positive_precision']:.4f}, "
          f"recall: {report['test']['positive_recall']:.4f}", flush=True)
    print(f"Saved {model_path} and {report_path}", flush=True)


def selection_score(report):
    metrics = report["out_of_fold"]
    return metrics["positive_precision"], metrics["positive_recall"]


if __name__ == "__main__":
    main()
