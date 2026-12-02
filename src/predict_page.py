"""Predict-tab UI for the first-20-review outlook model."""

from __future__ import annotations

from html import escape
import math

import joblib
import pandas as pd
import streamlit as st

from src.data_loader import (
    CATEGORY_FILES,
    catalog_path,
    load_historical_peers,
    load_product_catalog,
    peer_path,
)
from src.review_features import MODEL_PATH, goal_text, predict_uploaded_outlook
from src.styles import page_heading
from src.validation import validate_reviews


MODEL_CATEGORY = "All Beauty"


@st.cache_resource(show_spinner=False)
def load_model(model_version: int) -> dict:
    del model_version
    return joblib.load(MODEL_PATH)


def render_decision_card(predicted_success: bool, probability: float | None, goal: str) -> None:
    """Show the model's Yes/No result and, when calibrated, its success probability."""
    label = "Yes" if predicted_success else "No"
    icon = "👍" if predicted_success else "👎"
    status_class = "outlook-positive" if predicted_success else "outlook-negative"
    chance = (
        f'<p class="outlook-probability">Estimated chance: <strong>{"<1%" if probability < 0.01 else f"{probability:.0%}"}</strong></p>'
        if probability is not None else ""
    )
    st.markdown(
        f"""
        <section class="outlook-card {status_class}">
            <div class="outlook-title">Outlook</div>
            <div class="outlook-result"><span>{icon}</span><strong>{label}</strong></div>
            {chance}
            <p>Forecast for receiving {escape(goal)}.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_review_summary(reviews: pd.DataFrame) -> None:
    """Render the mockup-style summary panel after a valid upload."""
    average_stars = reviews["rating"].mean()
    days_to_20 = (reviews["date"].max() - reviews["date"].min()).days
    star_counts = reviews["rating"].value_counts().reindex([5, 4, 3, 2, 1], fill_value=0)
    breakdown = "".join(
        f'''
        <div class="rating-row">
          <span>{star} ★</span>
          <span class="rating-track"><span class="rating-fill" style="width: {count / len(reviews) * 100:.0f}%"></span></span>
          <span>{count}</span>
        </div>
        '''
        for star, count in star_counts.items()
    )
    st.markdown(
        f"""
        <section class="review-summary-card">
          <h3>Early review summary</h3>
          <div class="summary-content">
            <div class="summary-metric"><span>Average stars</span><strong>{average_stars:.2f}</strong></div>
            <div class="summary-metric"><span>Days to 20 reviews</span><strong>{days_to_20}</strong></div>
            <div class="rating-breakdown">{breakdown}</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def csv_template() -> bytes:
    """Create a small template that documents the required upload format."""
    example = pd.DataFrame(
        {
            "parent_asin": ["B00YQ6X8EO"] * 20,
            "rating": [5] * 20,
            "text": [f"Example review {number}" for number in range(1, 21)],
            "date": pd.date_range("2025-01-01", periods=20, freq="7D").strftime("%Y-%m-%d"),
            "verified_purchase": ["True"] * 20,
        }
    )
    return example.to_csv(index=False).encode("utf-8")


def resolve_uploaded_product(reviews: pd.DataFrame) -> tuple[str | None, str]:
    """Use catalog metadata when available, or display the uploaded product ID."""
    parent_asin = reviews["parent_asin"].iloc[0]
    for category in CATEGORY_FILES:
        source_path = catalog_path(category)
        if not source_path.is_file():
            continue
        catalog = load_product_catalog(category, source_path.stat().st_mtime_ns)
        product = catalog.loc[catalog["parent_asin"] == parent_asin, "product_name"]
        if not product.empty:
            return category, product.iloc[0]
    return None, parent_asin


def find_similar_products(reviews: pd.DataFrame, category: str, limit: int = 5) -> pd.DataFrame:
    """Rank category-matched historical products by first-20-review similarity."""
    comparison_path = peer_path(category)
    peers = load_historical_peers(category, comparison_path.stat().st_mtime_ns)
    peers = peers.loc[peers["parent_asin"].ne(reviews["parent_asin"].iloc[0])].copy()
    uploaded_stars = reviews["rating"].mean()
    uploaded_days = max((reviews["date"].max() - reviews["date"].min()).days, 0)
    uploaded_low_share = reviews["rating"].le(2).mean()

    rating_gap = ((peers["early_rating_mean"] - uploaded_stars).abs() / 0.50).clip(upper=1)
    time_gap = (
        (peers["days_to_20"].map(math.log1p) - math.log1p(uploaded_days)).abs() / math.log(2)
    ).clip(upper=1)
    low_star_gap = ((peers["early_low_rating_share"] - uploaded_low_share).abs() / 0.15).clip(upper=1)
    peers["similarity"] = 100 * (1 - 0.50 * rating_gap - 0.35 * time_gap - 0.15 * low_star_gap)
    closest_candidates = peers.sort_values(
        ["similarity", "later_review_count_365d"], ascending=[False, False]
    ).head(25)
    return closest_candidates.sort_values(
        ["last_20_rating_mean", "later_review_count_365d"], ascending=[False, False]
    ).head(limit)


def render_similar_products(reviews: pd.DataFrame, category: str) -> None:
    """Show outcomes for the closest category-matched historical products."""
    if not peer_path(category).exists():
        st.info("Historical comparison data is not available for this category yet.")
        return
    peers = find_similar_products(reviews, category)
    if peers.empty:
        st.info("No historical products were available for comparison.")
        return

    st.subheader("Similar historical products")
    st.caption(
        "Matches use only the first 20 reviews: average stars, days to reach 20 reviews, and low-star share. "
        "The table shows the highest recent ratings among the 25 closest matches."
    )
    median_later_reviews = peers["later_review_count_365d"].median()
    median_later_stars = peers["later_rating_mean_365d"].median()
    first, second = st.columns(2)
    first.metric("Median later reviews", f"{median_later_reviews:.0f}")
    second.metric("Median later stars", f"{median_later_stars:.2f}" if pd.notna(median_later_stars) else "—")

    display = peers[
        [
            "product_name",
            "early_rating_mean",
            "days_to_20",
            "later_review_count_365d",
            "later_rating_mean_365d",
            "last_20_rating_mean",
        ]
    ].rename(
        columns={
            "product_name": "Similar product",
            "early_rating_mean": "First 20 stars",
            "days_to_20": "Days to 20",
            "later_review_count_365d": "Later reviews",
            "later_rating_mean_365d": "Later stars",
            "last_20_rating_mean": "Current stars",
        }
    )
    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "First 20 stars": st.column_config.NumberColumn(format="%.2f"),
            "Days to 20": st.column_config.NumberColumn(format="%.0f"),
            "Later reviews": st.column_config.NumberColumn(format="%d"),
            "Later stars": st.column_config.NumberColumn(format="%.2f"),
            "Current stars": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def render_predict_page() -> None:
    page_heading(
        "Review forecast",
        "Predict review outlook",
        "Upload the first 20 reviews for one product to see its early signals and comparable historical outcomes.",
    )
    uploaded_file = st.file_uploader(
        "Upload first_20_reviews.csv",
        type=["csv"],
        help="Required columns: parent_asin (or asin), rating, text, date, verified_purchase.",
    )
    _, template_column, _ = st.columns([2, 1.2, 2])
    with template_column:
        st.download_button(
            "Download template",
            data=csv_template(),
            file_name="first_20_reviews_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_file is None:
        st.info("Required fields: parent_asin (or asin), rating, text, date, verified_purchase. Upload exactly 20 reviews.")
        return

    try:
        reviews = pd.read_csv(uploaded_file, dtype=str)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        st.error(f"This CSV could not be read: {error}")
        return

    reviews, errors = validate_reviews(reviews)
    if errors:
        for error in errors:
            st.error(error)
        return

    category, product_name = resolve_uploaded_product(reviews)
    st.subheader(product_name)
    if category is None:
        category = st.selectbox(
            "Product category", list(CATEGORY_FILES), index=None,
            key=f"uploaded_category_{reviews['parent_asin'].iloc[0]}",
        )
    else:
        st.markdown(f'<span class="category-chip">{escape(category)}</span>', unsafe_allow_html=True)

    st.success("20 / 20 valid reviews received.")
    summary_column, result_column = st.columns([3, 2], gap="large")

    with summary_column:
        render_review_summary(reviews)

    with result_column:
        if category is None:
            st.info("Select your product category to see its outlook.")
        elif category != MODEL_CATEGORY:
            st.info("The trained outlook model is available for All Beauty products.")
        elif not MODEL_PATH.is_file():
            st.info("The trained model is unavailable.")
        else:
            bundle = load_model(MODEL_PATH.stat().st_mtime_ns)
            render_decision_card(*predict_uploaded_outlook(bundle, reviews), goal_text(bundle))

    if category is not None:
        render_similar_products(reviews, category)

    with st.expander("Preview uploaded reviews"):
        st.dataframe(reviews, use_container_width=True, hide_index=True)

