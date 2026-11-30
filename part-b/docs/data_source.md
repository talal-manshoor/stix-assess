# Data source

## Why a Hugging Face mirror

The CFPB complaint API, the CSV export and the bulk download file no longer include the
consumer complaint narrative (checked 2026-11-29; the CFPB field reference confirms the
field was removed). Narratives are the input to triage, so the data comes from a public
mirror taken before the removal:
[`davidheineman/consumer-finance-complaints-large`](https://huggingface.co/datasets/davidheineman/consumer-finance-complaints-large)
(7,179,332 rows). `scripts/filter_hf.py` writes the slice with the original CFPB export
column names, so the rest of the pipeline works as if it read the official file.

## Slice and sample

- Slice: complaints received 2024-01-01 to 2024-03-31 that have a narrative:
  153,450 rows (`data/complaints_raw.csv`, not committed).
- Sample: 500 complaints with a narrative longer than 50 characters, at most 80 per
  product so credit reporting (109,872 of the 153,450) does not crowd out the other
  products, seed 42 (`data/complaints_500.csv`).

| Product | In slice | In sample |
|---|---:|---:|
| Credit reporting or other personal consumer reports | 109,872 | 53 |
| Debt collection | 15,126 | 49 |
| Credit card | 9,296 | 51 |
| Checking or savings account | 6,622 | 48 |
| Mortgage | 3,139 | 42 |
| Money transfer, virtual currency, or money service | 2,496 | 43 |
| Student loan | 2,307 | 37 |
| Vehicle loan or lease | 1,883 | 39 |
| Payday loan, title loan, personal loan, or advance loan | 1,319 | 42 |
| Prepaid card | 1,074 | 50 |
| Debt or credit management | 316 | 46 |

Narrative length in the sample: median 126 words, p90 400, max 1,992.

## Verification

`scripts/verify_sample.py --n 0` matches every sampled complaint, by complaint ID, against
the official CFPB bulk file (downloaded 2026-11-29). The official file has no narratives
but still has every other field.

- All 500 complaints were found in the official file.
- Date received, product, issue and state match for all 500.
- 479/500 match on every checked field. The other 21 differ only in company name.

| # | Complaint ID | Mirror (Hugging Face) | Official CFPB (Nov 2026) | Kind of difference |
|---|---|---|---|---|
| 1 | 8370637 | PORTFOLIO RECOVERY ASSOCIATES INC | Portfolio Recovery Associates, LLC | legal suffix |
| 2 | 8132678 | PORTFOLIO RECOVERY ASSOCIATES INC | Portfolio Recovery Associates, LLC | legal suffix |
| 3 | 8468152 | PORTFOLIO RECOVERY ASSOCIATES INC | Portfolio Recovery Associates, LLC | legal suffix |
| 4 | 8394805 | FISERV INC. | FISERV FINXACT CORE | parent vs business unit |
| 5 | 8445982 | FISERV INC. | FISERV FINXACT CORE | parent vs business unit |
| 6 | 8497080 | FISERV INC. | FISERV FINXACT CORE | parent vs business unit |
| 7 | 8285868 | BMO Bank, N.A. | BMO BANK NATIONAL ASSOCIATION | formatting |
| 8 | 8092461 | BMO Bank, N.A. | BMO BANK NATIONAL ASSOCIATION | formatting |
| 9 | 8401734 | BMO Bank, N.A. | BMO BANK NATIONAL ASSOCIATION | formatting |
| 10 | 8103978 | Neon Newco Corporation | Netspend Corporation | corporate rename |
| 11 | 8296632 | Neon Newco Corporation | Netspend Corporation | corporate rename |
| 12 | 8632894 | Neon Newco Corporation | Netspend Corporation | corporate rename |
| 13 | 8309617 | Onity Group Inc. | Ocwen Financial Corporation | corporate rename (Ocwen became Onity) |
| 14 | 8590249 | Onity Group Inc. | Ocwen Financial Corporation | corporate rename (Ocwen became Onity) |
| 15 | 8389355 | Onity Group Inc. | Ocwen Financial Corporation | corporate rename (Ocwen became Onity) |
| 16 | 8411136 | BlueChip Financial | Ningo Lending LLC dba Spotloan | different legal entity for the Spotloan brand |
| 17 | 8576760 | Credit Karma | Credit Karma, LLC | legal suffix |
| 18 | 8296059 | CMG MORTGAGE, INC | CMG Financial Services, Inc. | entity name change |
| 19 | 8461982 | STATE EMPLOYEES CREDIT UNION | STATE EMPLOYEES' CREDIT UNION | punctuation |
| 20 | 8472837 | Briteside Solutions LLC | Chelseamac, LLC dba Briteside Solutions | full legal name |
| 21 | 8526830 | VW Credit, Inc | VW Credit | legal suffix |

Grouped: 9 formatting or legal suffix only (PRA x3, BMO x3, Credit Karma, SECU, VW Credit),
7 corporate renames (Netspend x3, Ocwen x3, CMG), 5 parent or legal-entity naming
(Fiserv x3, Spotloan, Briteside). None affects triage, which reads only the narrative.

## Reproduce

Run from the repo root.

```bash
# 1. slice the mirror (downloads ~7.2M rows from Hugging Face)
python scripts/filter_hf.py            # -> data/complaints_raw.csv

# 2. draw the 500 sample
python scripts/sample_cfpb.py          # -> data/complaints_500.csv

# 3. optional: check against the official bulk file
#    download complaints.csv.zip from consumerfinance.gov into data/ first
python scripts/verify_sample.py --n 0
```
