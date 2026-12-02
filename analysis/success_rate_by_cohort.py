"""Six-month success rate by cutoff quarter, using ALL collected reviews (no reliable-end cut).

Shows the label collapse for cohorts whose follow-up window runs into the 2023 collection taper.
"""
import pandas as pd
from scripts.retrain_calibrated import build_products

for name in ["All_Beauty", "Beauty_and_Personal_Care"]:
    r = pd.read_parquet(f"data/{name}.reviews.parquet")
    p = build_products(r, int(r.timestamp.max()), name)
    p = p.loc[p.half_year.ge(0)]
    q = pd.to_datetime(p.cutoff, unit="ms").dt.to_period("Q")
    t = p.groupby(q).half_year.agg(products="size", success_rate="mean")
    print(f"\n{name}: six-month success rate by cutoff quarter (outcome window = next 180 days)")
    print(t.loc["2020Q1":].to_string(float_format=lambda x: f"{x:.1%}"))
