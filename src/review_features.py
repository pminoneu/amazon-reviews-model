"""Shared features from a product's first 20 reviews in chronological order."""

from pathlib import Path

import numpy as np
import pandas as pd


REVIEW_COUNT = 20
SECONDS_PER_DAY = 86_400
# Six-month goal, trained on All Beauty + Beauty & Personal Care, calibrated per category
# (see RETRAINING_REPORT.md). The previous annual model is results/all_beauty_model.joblib.
MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "retrain" / "combined_half_year_model.joblib"
ANNUAL_RULE = {"days": 365, "min_reviews": 24, "min_stars": 4.0, "late_days": None, "min_late_reviews": 0}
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


def upload_inputs(bundle: dict, reviews: pd.DataFrame) -> pd.DataFrame:
    """First-20 features for one validated upload, in the bundle's column order."""
    ordered = reviews.sort_values("date", kind="stable")
    dates = ordered["date"]
    elapsed = (dates - dates.iloc[0]).dt.total_seconds().to_numpy() / SECONDS_PER_DAY
    features = summarize_reviews(elapsed, ordered["rating"].to_numpy(), ordered["verified_purchase"].to_numpy())
    return pd.DataFrame([features], columns=bundle["input_columns"])


def predict_uploaded_reviews(bundle: dict, reviews: pd.DataFrame) -> bool:
    """Apply the deployed threshold to one validated upload."""
    return bool(predict_probability(bundle, upload_inputs(bundle, reviews)) >= category_threshold(bundle))


def predict_uploaded_outlook(bundle: dict, reviews: pd.DataFrame) -> tuple[bool, float | None]:
    """Yes/No plus the calibrated probability (None for older, uncalibrated bundles)."""
    probability = predict_probability(bundle, upload_inputs(bundle, reviews))
    calibrated = "calibrator" in bundle
    return bool(probability >= category_threshold(bundle)), probability if calibrated else None


def goal_text(bundle: dict) -> str:
    """Plain-language success goal of the model in the bundle."""
    rule = bundle.get("success_rule", ANNUAL_RULE)
    text = (f"at least {rule['min_reviews']} more reviews averaging {rule['min_stars']:.1f}+ stars "
            f"in the next {rule['days']} days")
    if rule.get("late_days"):
        text += f", with at least {rule['min_late_reviews']} of them after day {rule['late_days']}"
    return text


def predict_probability(bundle: dict, inputs: pd.DataFrame, category: str = "All_Beauty") -> float:
    """Model score; calibrated to a probability when the bundle carries a calibrator.

    Bundles from scripts/retrain_calibrated.py store a Platt calibrator (overall and per
    category). Older bundles have no calibrator and return the raw score, as before.
    """
    score = bundle["estimator"].predict_proba(inputs)[:, 1]
    calibrator = bundle.get("category_calibrators", {}).get(category, {}).get("calibrator") or bundle.get("calibrator")
    if calibrator is not None:
        clipped = np.clip(score, 1e-6, 1 - 1e-6)
        score = calibrator.predict_proba(np.log(clipped / (1 - clipped)).reshape(-1, 1))[:, 1]
    return float(score[0])


def category_threshold(bundle: dict, category: str = "All_Beauty") -> float:
    return bundle.get("category_calibrators", {}).get(category, {}).get("threshold", bundle["threshold"])
