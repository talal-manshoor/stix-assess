# Part B: LLM complaint triage

A batch pipeline that reads a consumer complaint narrative and returns a structured triage record (illustrative example):

```json
{
  "category": "fraud_or_unauthorized",
  "urgency": "high",
  "summary": "Consumer reports three card charges they did not make and the bank refused to refund them.",
  "requires_human": true,
  "confidence_note": "Could be payment_or_transfer_issue if the consumer did authorise the merchant."
}
```

The model is Qwen3 (thinking off), self-hosted with vLLM and called through its OpenAI-compatible API.
The data is 500 real CFPB complaints from Q1 2024.

## Quick start

```bash
python -m venv .venv && source .venv/Scripts/activate      # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env                                        # set QWEN_BASE_URL to your vLLM server

python scripts/check_qwen.py                                # server reachable, model name right, JSON comes back
python run_triage.py --limit 3                              # smoke test
python run_triage.py                                        # all 500 -> results/qwen/qwen.jsonl
python evaluate.py                                          # metrics -> results/qwen/eval/
```

`run_triage.py` can be resumed: complaints that are already in the output file are skipped.
The results of the full run are committed, so `python evaluate.py` works without a model server.

## How it works

```
narrative -> prompt -> Qwen (JSON schema enforced) -> parse -> validate -> guards -> record
                                ^                                 |
                                +---- repair retry (max 3) -------+
```

1. **Prompt** (`src/prompt.py`). The prompt is built from `configs/taxonomy.yaml`: categories, the 5 decision rules for overlapping categories, the urgency rubric and the requires_human rules. Because the prompt, the schema and the labelling rules are all built from that one file, they cannot drift apart. The complaint goes inside `<complaint>` tags and is marked as untrusted data.
2. **Structured output** (`src/schema.py`). This is a Pydantic model whose `category` field is an enum built from the taxonomy. It is sent to vLLM as a JSON schema, so decoding is constrained and the model cannot produce a category that does not exist. The schema asks for three short reasons (one each for category, urgency and requires_human) before the decisions, so the model writes its reasoning before it commits to an answer.
3. **Parse and validate** (`src/qwen_llm.py`, `src/triage.py`). The client strips `<think>` blocks and code fences, then extracts the last JSON object in the reply. Pydantic then validates it. If validation fails, the error goes back to the model and it is asked to correct its answer, with up to 3 attempts in total. Timeouts, connection errors and 5xx responses are retried separately, with backoff.
4. **Fallback.** A complaint is never dropped. If every attempt fails, the record becomes `category=other, urgency=medium, requires_human=true` and the failure is recorded in the output.
5. **Guards** (`src/guards.py`). Deterministic rules run after the model. They can only make a record more cautious (force `requires_human`, raise urgency), never less. `requires_human` is forced for:
   - fraud or `other`
   - high urgency
   - legal, hardship, health or self-harm keywords
   - Older American or Servicemember tags
   - text that looks like prompt injection
6. **Telemetry.** Every record stores the model's raw answer (before guards) and the reasons for any guard override. It also stores the number of attempts, errors, tokens, latency and timestamps, so all the numbers below are computed from the output file.

### Taxonomy

The 8 categories are routing destinations (who handles it), not products:

| Category | Covers |
|---|---|
| `fraud_or_unauthorized` | identity theft, unauthorised transactions, scams, account takeover |
| `credit_report_dispute` | wrong items on a credit report, failed investigations |
| `debt_collection_conduct` | debt not owed, no validation, harassment, threats |
| `fees_and_charges` | unexpected fees or interest, wrong amount charged |
| `payment_or_transfer_issue` | failed, delayed or misapplied payments and transfers |
| `account_access_or_management` | opening, closing, freezing, login, card problems |
| `loan_servicing_or_hardship` | mortgage, student, auto or personal loan servicing, inability to repay |
| `other` | customer service, marketing, anything else |

The full rules are in [docs/labelling_rules.md](docs/labelling_rules.md).

## Data

The CFPB API and bulk file no longer include narratives, so the narratives come from a public Hugging Face mirror.
I took the Q1 2024 complaints that have a narrative (153,450 rows) and sampled 500 of them, with at most 80 per product so credit reporting does not dominate.
Then I checked the 500 against the official CFPB file. 479 match exactly; the other 21 differ only in how the company name is written.
Details and the commands to reproduce the data are in [docs/data_source.md](docs/data_source.md).

## Evaluation

### What "correct" means

- **category:** an exact match with the label.
- **urgency:** an exact match. I also report the direction of each miss separately. Under-triage (predicting lower urgency than the label) is the costly error; over-triage only costs reviewer time.
- **requires_human:** recall matters most. A sensitive case (fraud, a legal threat, hardship) that gets auto-closed is the worst outcome. A false positive only costs a review, so I accept lower precision.

### Labels

| Set | Size | How it was made | Used for |
|---|---:|---|---|
| Gold | 56 | Stratified across categories, with sensitive cases over-sampled. Drafted by Claude using the rules in `docs/labelling_rules.md`, then reviewed by me row by row. | Headline numbers |
| Reference | 500 | Labelled by Claude with the same rules, not reviewed. It is an LLM judge, not ground truth. | Checking that the gold results hold at a larger scale, and per-category weaknesses |

### Results (gold, n=56)

"Before guards" is the raw model answer; "after guards" is what the pipeline outputs.

| Metric | After guards | Before guards |
|---|---:|---:|
| Category accuracy | 0.714 | 0.714 |
| Category Cohen kappa | 0.655 | 0.655 |
| Urgency accuracy | 0.786 | 0.786 |
| Urgency under-triage (too low) | 0.071 | 0.071 |
| Urgency over-triage (too high) | 0.143 | 0.143 |
| High-urgency recall | 0.812 | 0.812 |
| requires_human recall | **0.962** | 0.885 |
| requires_human precision | 0.543 | 0.535 |
| Share flagged for human | 0.821 | 0.768 |

Scale check on the 500 reference labels, after guards:

| Metric | Value |
|---|---:|
| Category accuracy | 0.684 |
| Urgency accuracy | 0.534 |
| Urgency under-triage | 0.056 |
| requires_human recall | 0.938 |
| requires_human precision | 0.569 |

### What the numbers say

- **The guards earn their place.** They move requires_human recall from 0.885 to 0.962, which means 2 of the 3 sensitive gold cases the model missed are caught. The one remaining miss is a high-urgency payment complaint that the model rated medium.
- **Category accuracy is about 0.7 on both sets.** On gold, the main confusions are:
  - account access or loan servicing labelled as `other` (6 cases)
  - debt collection labelled as a credit report dispute (3 cases), which is the R1/R2 overlap
  - payment problems labelled as fees (2 cases)
- **`other` is over-used.** On the reference set, `other` has precision 0.20 (56 predicted against 19 in the labels), and `account_access_or_management` has recall 0.42. These two categories are where the prompt or taxonomy needs the most work.
- **Urgency mostly errs on the safe side.** On gold, under-triage is 7% and over-triage is 14%. The lower urgency accuracy on the reference set (0.53) is mostly disagreement over where medium ends and high begins. The reference labels are not human-checked, so I treat that number as a warning, not a result.
- **Too many complaints go to a human.** About 74-82% are flagged, partly by design: every fraud, `other` and high-urgency case goes to a human. In production, this flag rate is the main cost lever. Tightening it is a business decision and should be measured against recall, not tuned blind.

`results/qwen/eval/gold_errors.csv` lists every gold row that has a wrong field. Each row shows the label, the final prediction, the raw prediction and the model's reasons.

### Reliability (500 complaints)

| Metric | Value |
|---|---:|
| First-try valid JSON | 100% |
| Repair retries | 0 |
| Fallback records | 0 |
| API errors | 0 |
| Max-token hits | 0 |
| Records changed by guards | 6.6% |

Constrained decoding means the parse, repair and fallback path was never triggered in this run. That path is still there for providers or models that do not support a JSON schema.

## Failure modes and how they are handled

| Risk | Handling |
|---|---|
| Hallucinated category | The category enum is enforced at decoding time (vLLM JSON schema) and again by Pydantic. An invalid value triggers a repair retry, then the fallback record. |
| Malformed or partial JSON | Think blocks and fences are stripped, then the last JSON object is extracted. After that come schema validation, up to 2 repair retries, and the fallback. Hitting the max-token limit is logged. |
| Prompt injection in the complaint | The complaint is fenced in `<complaint>` tags, and any such tags inside the complaint text are removed so it cannot close the fence. The prompt says the complaint is data, not instructions. A regex guard forces `requires_human` on injection-like text. The model only fills a fixed schema, so a successful injection could at worst produce a wrong label, not an action. |
| Sensitive cases auto-closed | The guards force human review for fraud, legal threats, hardship, health, self-harm and protected tags (Older American, Servicemember). Self-harm language also raises urgency to high. |
| Long input | Narratives are cut at 2,000 words. None of the 500 needed it (the longest has 1,992 words). |
| Model or server down | Transport retries with backoff, then a fallback record that is flagged for a human. Nothing is dropped silently. |

**Limitation:** none of the 500 real complaints contained injection-like text, so the injection defences are implemented but not measured. The next step would be a small adversarial test set.

## Cost and latency

Measured over the 500-complaint run, with 4 parallel requests to one vLLM server:

| Per complaint | Mean | p50 | p95 | Max |
|---|---:|---:|---:|---:|
| Latency (s) | 3.89 | 3.85 | 4.81 | 8.82 |
| Tokens in | 1,118 | 1,039 | 1,557 | 3,562 |
| Tokens out | 273 | 272 | 342 | 390 |

- **Throughput:** 3,232 complaints per hour.
- **At 50,000 complaints/month:**
  - 55.9M input tokens and 13.6M output tokens
  - about 15.5 server-hours of the current setup
- **Example cost:**
  - Self-hosted, at an assumed $2/hour for one GPU, that is about $31 a month, or roughly $0.0006 per complaint. The batch is small enough to fit in a nightly job.
  - For a hosted API, run `python evaluate.py --price-in X --price-out Y` (USD per 1M tokens) to get the monthly cost.
- **System prompt:** it is 856 tokens, 77% of the input. It is the same on every call, so prefix caching (on by default in vLLM, and discounted by most APIs) cuts the real input cost a lot. Output tokens are mostly the three reasons. They could be dropped to save about half the output, at the cost of explainability.

## What I would measure at scale

- **Weekly human audit:**
  - a stratified sample (e.g. 200 complaints) labelled by agents, with sensitive cases over-sampled
  - track requires_human recall and urgency under-triage as the two hard limits
  - track category accuracy as the main quality number
- **Agent overrides:** how often agents re-route a ticket or change its urgency. This is a free, continuous label signal.
- **Drift:** the category and urgency mix per week, the share sent to `other`, and the flag rate. A jump in any of these means the input changed or the model did.
- **Pipeline health:**
  - first-try valid rate, fallback rate, API errors
  - p95 latency and tokens per complaint
  - guard override rate, broken down by reason
- **Prompt changes:** every prompt has a hash in the run file. Re-run the gold set before shipping a change and compare. For example, `run_triage.py --no-rules` runs the prompt without the decision rules, to test whether they help.

## Repo layout

```
configs/        llm.yaml (server and decoding), taxonomy.yaml (categories, rules, rubric)
src/            prompt, schema, LLM client, triage loop, guards, run summary
run_triage.py   batch triage -> results/<name>/<name>.jsonl + run summary + system prompt
evaluate.py     metrics vs gold and reference -> results/<name>/eval/
scripts/        data download, sampling, verification, label sheet, server check
notebooks/      01_eda (the sample), 02_taxonomy (designing the categories)
data/           500 sample, 56 gold labels, 500 reference labels
docs/           data source and labelling rules
results/qwen/   the full run and its evaluation
```
