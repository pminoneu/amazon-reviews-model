"""Check whether review volume tapers near the end of the dataset (right-censoring)."""
import gzip, json, sys
from collections import Counter
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/All_Beauty.jsonl.gz"
months = Counter()
with gzip.open(path, "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        months[pd.Timestamp(r["timestamp"], unit="ms").strftime("%Y-%m")] += 1
s = pd.Series(months).sort_index()
print("dataset end:", s.index[-1])
print(s.loc["2020-01":].to_string())
