"""Shared features from a product's first 20 reviews in chronological order."""

from pathlib import Path

import numpy as np
import pandas as pd


REVIEW_COUNT = 20
SECONDS_PER_DAY = 86_400
MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "all_beauty_model.joblib"
BASE_FEATURES = ["early_rating_mean", "days_to_20", "early_verified_share", "early_low_rating_share"]
PACE_FEATURES = [
    "log_days_to_5",
    "log_last_5_span",
    "log_last_10_span",
    "log_gap_median",
    "log_gap_max",
    "reviews_in_last_30_days",
]


def summarize_reviews(elapsed_days, ratings, verified_purchases) -> dict[str, float]:
    """Summarize 20 ordered reviews using elapsed days since the first review."""
    gaps = np.diff(elapsed_days)
    return {
        "early_rating_mean": float(np.mean(ratings)),
        "days_to_20": float(elapsed_days[-1]),
        "early_verified_share": float(np.mean(verified_purchases)),
        "early_low_rating_share": float(np.mean(ratings <= 2)),
        "log_days_to_5": float(np.log1p(elapsed_days[4])),
        "log_last_5_span": float(np.log1p(elapsed_days[-1] - elapsed_days[-5])),
        "log_last_10_span": float(np.log1p(elapsed_days[-1] - elapsed_days[-10])),
        "log_gap_median": float(np.log1p(np.median(gaps))),
        "log_gap_max": float(np.log1p(gaps.max())),
        "reviews_in_last_30_days": float(np.count_nonzero(elapsed_days[-1] - elapsed_days <= 30)),
    }


def predict_uploaded_reviews(bundle: dict, reviews: pd.DataFrame) -> bool:
    """Apply the deployed threshold to one validated upload."""
    ordered = reviews.sort_values("date", kind="stable")
    dates = ordered["date"]
    elapsed = (dates - dates.iloc[0]).dt.total_seconds().to_numpy() / SECONDS_PER_DAY
    features = summarize_reviews(elapsed, ordered["rating"].to_numpy(), ordered["verified_purchase"].to_numpy())
    inputs = pd.DataFrame([features], columns=bundle["input_columns"])
    score = bundle["estimator"].predict_proba(inputs)[0, 1]
    return bool(score >= bundle["threshold"])
