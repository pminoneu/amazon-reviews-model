"""Validation for the fixed first-20-review prediction input."""

from __future__ import annotations

import pandas as pd

from src.review_features import REVIEW_COUNT


REQUIRED_COLUMNS = {"parent_asin", "rating", "text", "date", "verified_purchase"}


def normalize_columns(reviews: pd.DataFrame) -> pd.DataFrame:
    """Accept a few common header variations and return consistent names."""
    normalized = {
        column: column.strip().lower().replace(" ", "_")
        for column in reviews.columns
    }
    aliases = {
        "stars": "rating",
        "review_text": "text",
        "review_date": "date",
        "timestamp": "date",
        "verified": "verified_purchase",
        "is_verified_purchase": "verified_purchase",
        "asin": "parent_asin",
        "product_asin": "parent_asin",
        "product_id": "parent_asin",
    }
    reviews = reviews.rename(columns=normalized)
    for alias, name in aliases.items():
        if name not in reviews.columns and alias in reviews.columns:
            reviews = reviews.rename(columns={alias: name})
    return reviews


def validate_reviews(reviews: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return standardized reviews and user-facing validation errors."""
    reviews = normalize_columns(reviews.copy())
    errors: list[str] = []

    if not reviews.columns.is_unique:
        return reviews, ["Use each CSV column name only once."]

    missing = REQUIRED_COLUMNS - set(reviews.columns)
    if missing:
        errors.append("Missing required column(s): " + ", ".join(sorted(missing)) + ".")
        return reviews, errors

    if len(reviews) != REVIEW_COUNT:
        errors.append(f"Upload exactly {REVIEW_COUNT} reviews; this file contains {len(reviews)}.")

    asins = reviews["parent_asin"].fillna("").astype(str).str.strip()
    if asins.eq("").any():
        errors.append("Each review needs a parent_asin (or asin) value.")
    elif asins.nunique() != 1:
        errors.append("All 20 reviews must have the same parent_asin.")
    reviews["parent_asin"] = asins

    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
    if reviews["rating"].isna().any() or not reviews["rating"].between(1, 5).all():
        errors.append("Each rating must be a number from 1 to 5.")

    dates = reviews["date"].astype("string").str.strip()
    seconds = dates.str.fullmatch(r"\d{9,10}", na=False)
    milliseconds = dates.str.fullmatch(r"\d{12,13}", na=False)
    parsed = pd.to_datetime(dates.mask(seconds | milliseconds), format="mixed", errors="coerce", utc=True)
    parsed.loc[seconds] = pd.to_datetime(dates[seconds].astype("int64"), unit="s", errors="coerce", utc=True)
    parsed.loc[milliseconds] = pd.to_datetime(dates[milliseconds].astype("int64"), unit="ms", errors="coerce", utc=True)
    reviews["date"] = parsed
    if reviews["date"].isna().any():
        errors.append("Each date must be a valid date or timestamp.")

    if reviews["text"].fillna("").astype(str).str.strip().eq("").any():
        errors.append("Each review needs non-empty text.")

    accepted_flags = {"true", "false", "yes", "no", "1", "0"}
    flags = reviews["verified_purchase"].astype(str).str.strip().str.lower()
    if not flags.isin(accepted_flags).all():
        errors.append("verified_purchase must use True/False, Yes/No, or 1/0.")
    reviews["verified_purchase"] = flags.isin({"true", "yes", "1"})

    return reviews, errors
