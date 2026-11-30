"""Build the gold-labelling sheet: a stratified sample to label by hand.

Stratified on the silver category so every category is represented, plus every
complaint with a sensitive signal is over-sampled (those are the costly errors).
Open the CSV in Excel / Google Sheets, fill the gold_* columns, save as
data/gold_labels.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.taxonomy import load_taxonomy, silver_labels

SENSITIVE = r"identity theft|fraud|unauthori[sz]ed|scam|stolen|lawyer|attorney|lawsuit|\bsue\b|court|evict|foreclos|bankrupt|suicid"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/complaints_500.csv")
    p.add_argument("--out", default="data/gold_labels_todo.csv")
    p.add_argument("--per-category", type=int, default=7)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(a.data, dtype=str)
    df["silver"] = silver_labels(df["issue"], load_taxonomy())
    df["sensitive_hint"] = df["narrative"].str.contains(SENSITIVE, case=False, regex=True)

    # Half of each category's quota from sensitive complaints, half from the rest.
    parts = []
    for _, g in df.groupby("silver"):
        k = min(a.per_category, len(g))
        sens = g[g["sensitive_hint"]].sample(min(k // 2, g["sensitive_hint"].sum()), random_state=a.seed)
        rest = g.drop(sens.index).sample(k - len(sens), random_state=a.seed)
        parts += [sens, rest]
    sheet = pd.concat(parts).sample(frac=1, random_state=a.seed)

    sheet = sheet[["complaint_id", "product", "issue", "tags", "narrative"]].assign(
        gold_category="", gold_urgency="", gold_requires_human="", notes="")
    sheet.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(sheet)} complaints -> {a.out}")
    print(df.loc[sheet.index, "silver"].value_counts().to_string())


if __name__ == "__main__":
    main()