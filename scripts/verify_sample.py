"""Cross-check sampled complaints against the official CFPB bulk file.

The official file no longer has narratives, but it still has every other field,
so matching metadata on complaint ID shows the mirror is faithful.
"""
import argparse

import pandas as pd

FIELDS = {"date_received": "Date received", "product": "Product", "issue": "Issue",
          "company": "Company", "state": "State"}
DETAIL_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/detail/{}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="data/complaints_500.csv")
    p.add_argument("--official", default="data/complaints.csv.zip")
    p.add_argument("--n", type=int, default=5, help="0 = check every sampled row")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    sample = pd.read_csv(a.sample, dtype=str)
    picked = sample if a.n == 0 else sample.sample(a.n, random_state=a.seed)
    ids = set(picked["complaint_id"])

    found = []
    for chunk in pd.read_csv(a.official, compression="infer", dtype=str,
                             usecols=["Complaint ID", *FIELDS.values()], chunksize=500_000):
        found.append(chunk[chunk["Complaint ID"].isin(ids)])
    official = pd.concat(found).set_index("Complaint ID")

    mismatches = 0
    for _, row in picked.iterrows():
        cid = row["complaint_id"]
        if cid not in official.index:
            print(f"{cid}: NOT FOUND in official file")
            mismatches += 1
            continue
        off = official.loc[cid]
        diffs = [f"{k}: mirror={row[k]!r} official={off[v]!r}"
                 for k, v in FIELDS.items()
                 if str(row[k])[:10 if k == "date_received" else None]
                 != str(off[v])[:10 if k == "date_received" else None]]
        mismatches += bool(diffs)
        print(f"{cid}: {'OK' if not diffs else 'DIFF'}  {DETAIL_URL.format(cid)}")
        for d in diffs:
            print("    " + d)
    print(f"\n{len(picked) - mismatches}/{len(picked)} rows match the official file")


if __name__ == "__main__":
    main()