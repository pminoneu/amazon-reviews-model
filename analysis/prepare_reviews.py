"""Convert a raw Amazon Reviews 2023 file into a compact, deduplicated parquet table.

Keeps only what the first-20 features and the success labels need:
parent_asin, timestamp (ms), rating, verified_purchase.

Exact duplicates are removed the same way as the original pipeline: two records
are duplicates when their full JSON (keys sorted) is identical.

Usage:
    python -m analysis.prepare_reviews data/All_Beauty.jsonl.gz
    python -m analysis.prepare_reviews data/Beauty_and_Personal_Care.jsonl.gz
"""

from argparse import ArgumentParser
import gzip
import hashlib
from pathlib import Path

import orjson
import pandas as pd


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.reviews.with_name(args.reviews.name.replace(".jsonl.gz", ".reviews.parquet"))

    seen = set()
    asins, stamps, ratings, verified = [], [], [], []
    raw = duplicates = 0
    with gzip.open(args.reviews, "rb") as source:
        for line in source:
            raw += 1
            record = orjson.loads(line)
            # 16-byte digest of the canonical JSON keeps memory bounded on the 24M-row file.
            digest = hashlib.blake2b(orjson.dumps(record, option=orjson.OPT_SORT_KEYS), digest_size=16).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            asins.append(record["parent_asin"])
            stamps.append(record["timestamp"])
            ratings.append(record["rating"])
            verified.append(bool(record["verified_purchase"]))
            if raw % 2_000_000 == 0:
                print(f"  {raw:,} lines read", flush=True)

    table = pd.DataFrame({
        "parent_asin": pd.Categorical(asins),
        "timestamp": pd.array(stamps, dtype="int64"),
        "rating": pd.array(ratings, dtype="float32"),
        "verified_purchase": pd.array(verified, dtype="bool"),
    })
    table.to_parquet(output, index=False)
    print(f"{args.reviews.name}: {raw:,} raw reviews, {duplicates:,} exact duplicates removed, "
          f"{len(table):,} kept, {table['parent_asin'].nunique():,} parent products -> {output}")


if __name__ == "__main__":
    main()
