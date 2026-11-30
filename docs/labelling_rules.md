# Labelling rules

These are the rules used for the gold and reference labels. They are the same rules the
model receives in its system prompt; the source of truth is `configs/taxonomy.yaml`.

## Labels

| File | Rows | How it was made | Used for |
|---|---:|---|---|
| `data/gold_labels.csv` | 56 | Drafted by Claude with these rules, then reviewed by the owner row by row. | Headline metrics |
| `data/reference_labels_claude_500.csv` | 500 | Labelled by Claude with the same rules, not human-reviewed (LLM-judge reference, not ground truth). | Scale checks only |

## Categories

Pick exactly one. The category is the routing destination: what kind of problem needs
handling, not which product it is about.

| Category | Description |
|---|---|
| `fraud_or_unauthorized` | Identity theft, transactions or accounts the consumer did not authorise, scams, account takeover. |
| `credit_report_dispute` | Wrong or unrecognised information on a credit report, or a failed investigation of it. |
| `debt_collection_conduct` | Collection of a debt not owed, missing validation, threats, harassment, misleading statements. |
| `fees_and_charges` | Unexpected fees or interest, overdraft, wrong amount charged, unclear terms. |
| `payment_or_transfer_issue` | A payment, purchase or transfer that failed, was delayed, misapplied or disputed. |
| `account_access_or_management` | Opening, closing, freezing or using an account or card; access and login problems. |
| `loan_servicing_or_hardship` | Servicing of a mortgage, student, vehicle or personal loan; repossession; inability to repay. |
| `other` | Customer service, marketing, add-on products, or anything that fits no category above. |

## Decision rules for overlapping categories

- **R1.** If the ask is to remove or block items on a credit report, use
  `credit_report_dispute`, even when identity theft is the cause. Use
  `fraud_or_unauthorized` when money was taken, transactions were unauthorised, or an
  account was taken over.
- **R2.** If a debt collector is actively contacting or pursuing the consumer, use
  `debt_collection_conduct`.
- **R3.** If the company froze an account on suspicion of fraud and the consumer is not
  the victim, use `account_access_or_management`.
- **R4.** Statute citations and template dispute letters are classified by the actual
  ask; they are not a legal threat unless the consumer says they will sue, has a lawyer,
  or there is a court case.
- **R5.** Words like "scam" or "illegal" used loosely about bad service do not make a
  complaint fraud.

## Urgency

- **high:** Money is being lost or is inaccessible now (fraud, theft, frozen funds needed
  for essentials), or harm is imminent (foreclosure, repossession, eviction, legal action
  with a date), or a vulnerable consumer is being actively harmed.
- **medium:** Real financial harm or error that is not time-critical (wrong fees, credit
  report errors, disputed debts, payment misapplied).
- **low:** Service quality, information requests, marketing, or problems already resolved.

## requires_human

True if any of these apply.

Hard rules:

- category is `fraud_or_unauthorized`
- category is `other`
- urgency is high
- legal threat or attorney involvement
- hardship, health or self-harm language
- consumer tagged Older American or Servicemember and reports financial harm

Soft rules:

- the labeller is unsure between two categories
- the narrative is too short, garbled or contradictory to triage

## Notes

- `XXXX` and `XX/XX` in narratives are CFPB privacy redactions, not errors.
- Labels come from reading the narrative, not from the consumer-selected CFPB `issue` field.
