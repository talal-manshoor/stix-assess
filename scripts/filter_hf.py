"""Load an archived CFPB mirror from Hugging Face and keep one documented slice.

CFPB removed complaint narratives from its API and bulk file (Nov 2026), so we
use a public mirror taken before the removal. Keeps complaints received in
[--start, --end] that have a narrative, written with the original CFPB export
column names so sample_cfpb.py works unchanged.
"""
import argparse

import pandas as pd

# mirror (API-style) name -> CFPB export name
TO_EXPORT = {"date_received": "Date received", "product": "Product",
             "sub_product": "Sub-product", "issue": "Issue",
             "sub_issue": "Sub-issue",
             "complaint_what_happened": "Consumer complaint narrative",
             "company": "Company", "state": "State", "tags": "Tags",
             "submitted_via": "Submitted via",
             "company_response": "Company response to consumer",
             "complaint_id": "Complaint ID"}


def filter_slice(df, start, end):
    """Return rows in [start, end] with a non-empty narrative, plus a per-year report."""
    date = pd.to_datetime(df["date_received"].str[:10], errors="coerce")
    has_text = df["complaint_what_happened"].fillna("").str.strip().ne("")
    report = pd.DataFrame({"year": date.dt.year, "has_text": has_text}) \
        .groupby("year")["has_text"].agg(rows="size", with_narrative="sum")
    keep = date.between(pd.Timestamp(start), pd.Timestamp(end)) & has_text
    return df[keep].rename(columns=TO_EXPORT), report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="davidheineman/consumer-finance-complaints-large")
    p.add_argument("--split", default="train")
    p.add_argument("--out", default="data/complaints_raw.csv")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2024-03-31")
    a = p.parse_args()

    from datasets import load_dataset
    ds = load_dataset(a.dataset, split=a.split).select_columns(list(TO_EXPORT))
    print(f"loaded {len(ds):,} rows from {a.dataset}")

    # Coarse filter on disk (ISO date strings sort correctly), exact filter in pandas.
    def in_window(batch):
        return [a.start <= (d or "")[:10] <= a.end and bool((t or "").strip())
                for d, t in zip(batch["date_received"], batch["complaint_what_happened"])]

    ds = ds.filter(in_window, batched=True, batch_size=50_000)
    out, report = filter_slice(ds.to_pandas(), a.start, a.end)
    print("\nrows and narratives per year (after window filter):\n" + report.to_string())
    out.to_csv(a.out, index=False)
    print(f"\nwrote {len(out):,} rows ({a.start} to {a.end}, with narrative) to {a.out}")
    print(out["Product"].value_counts().to_string())


if __name__ == "__main__":
    main()