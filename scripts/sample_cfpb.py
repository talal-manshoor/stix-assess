"""Draw the documented 500-complaint sample from the filtered CFPB slice.

Caps each product so credit reporting (the vast majority of complaints)
does not crowd out the other products.
"""
import argparse

import pandas as pd

RENAME = {"Complaint ID": "complaint_id", "Date received": "date_received",
          "Product": "product", "Sub-product": "sub_product", "Issue": "issue",
          "Sub-issue": "sub_issue", "Company": "company", "State": "state",
          "Submitted via": "submitted_via",
          "Company response to consumer": "company_response", "Tags": "tags",
          "Consumer complaint narrative": "narrative"}


def stratified_sample(df, n, per_product_cap, seed):
    df = df[df["narrative"].fillna("").str.len() > 50]
    capped = df.sample(frac=1, random_state=seed).groupby("product").head(per_product_cap)
    return capped.sample(min(n, len(capped)), random_state=seed).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/complaints_raw.csv")
    p.add_argument("--out", default="data/complaints_500.csv")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--per-product-cap", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(a.raw, dtype=str).rename(columns=RENAME)
    sample = stratified_sample(df, a.n, a.per_product_cap, a.seed)
    sample = sample[list(RENAME.values())]
    sample.to_csv(a.out, index=False)

    print(f"pool: {len(df):,} complaints, sample: {len(sample)} -> {a.out}\n")
    print(sample["product"].value_counts().to_string())
    words = sample["narrative"].str.split().str.len()
    print(f"\nnarrative words: median {words.median():.0f}, "
          f"p90 {words.quantile(0.9):.0f}, max {words.max()}")


if __name__ == "__main__":
    main()