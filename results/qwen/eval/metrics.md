# Evaluation: results/qwen/qwen.jsonl

## Gold set (n=56, human-reviewed)

| Metric | After guards | Before guards |
|---|---|---|
| Category accuracy | 0.714 | 0.714 |
| Category Cohen kappa | 0.655 | 0.655 |
| Urgency accuracy | 0.786 | 0.786 |
| Urgency under-triage (too low) | 0.071 | 0.071 |
| Urgency over-triage (too high) | 0.143 | 0.143 |
| High-urgency recall | 0.812 | 0.812 |
| requires_human recall | 0.962 | 0.885 |
| requires_human precision | 0.543 | 0.535 |
| Share flagged for human | 0.821 | 0.768 |

## Scale check (n=500, LLM-judge reference, not ground truth), after guards

| Metric | Value |
|---|---|
| Category accuracy | 0.684 |
| Urgency accuracy | 0.534 |
| Urgency under-triage (too low) | 0.056 |
| requires_human recall | 0.938 |
| requires_human precision | 0.569 |

## Reliability

| Metric | Value |
|---|---|
| Records | 500 |
| First-try valid JSON | 1.000 |
| Repair retries | 0 |
| Fallback records | 0 |
| API errors (retried) | 0 |
| Max-token hits | 0 |
| Share of records changed by guards | 0.066 |

## Latency and tokens per complaint

| Metric | Mean | p50 | p95 | Max |
|---|---|---|---|---|
| Latency (s) | 3.89 | 3.85 | 4.81 | 8.82 |
| Tokens in | 1,118 | 1,039 | 1,557 | 3,562 |
| Tokens out | 273 | 272 | 342 | 390 |

System prompt: 856 tokens, 0.765 of input tokens.

## Throughput and projection (50,000 complaints/month)

| Metric | Value |
|---|---|
| Measured throughput (complaints/hour) | 3,232 |
| Input tokens per month (M) | 55.9 |
| Output tokens per month (M) | 13.6 |
| GPU hours per month at measured throughput | 15.5 |
