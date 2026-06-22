# Evaluation Report -- Multi-Modal Evidence Review

## 1. Strategies compared

Two prompting strategies are compared on `dataset/sample_claims.csv` (20
labeled rows), via `evaluation/main.py`:

| Strategy | Description |
|---|---|
| **A -- with_history** (final strategy, used for `output.csv`) | Full prompt: images + claim conversation + evidence requirements + user claim history. |
| **B -- without_history** | Identical prompt, with the user-history section removed entirely. |

This is a deliberate test of the problem statement's core instruction:
*"User history can add risk context, but should not override clear visual
evidence by itself."* If it's working correctly:

- `claim_status` accuracy should be **similar** between A and B, since the
  images and conversation -- not history -- should be driving that decision.
- Risk-flag coverage (catching `user_history_risk` / `manual_review_required`
  where the expected label includes them) should be **higher** in A, since
  that's the one place history is actually supposed to matter.

**Strategy A is the one used to generate the final `output.csv`**, since it
matches the spec's intent of using history as additional context rather than
discarding it.

## 2. Metrics on sample_claims.csv

> Run `python evaluation/main.py` and paste the printed table (and/or the
> contents of `evaluation/sample_metrics.json`) here. This requires a live
> `GEMINI_API_KEY` and was not executed as part of building this codebase --
> the harness itself was tested end-to-end with mocked model responses
> against the real dataset (see "Testing performed" below), but live
> accuracy numbers need to come from an actual run against Gemini.

```
field                          with_history    without_history
evidence_standard_met          TBD             TBD
issue_type                     TBD             TBD
object_part                    TBD             TBD
claim_status                   TBD             TBD
valid_image                    TBD             TBD
severity                       TBD             TBD
risk_flags_jaccard             TBD             TBD
```

### Testing performed without live API calls

Since model calls weren't run live while building this, the rest of the
pipeline was verified directly against the real dataset:

- CSV loading (`claims.csv`, `sample_claims.csv`, `user_history.csv`,
  `evidence_requirements.csv`) against the actual files.
- Image path resolution and resizing against the actual image folders
  (caught and fixed a bug where `image_paths` are relative to `dataset/`,
  not the repo root).
- Evidence-requirement lookup against the real 11-row requirements table.
- Prompt construction, inspected against real claim rows including
  Hindi-English code-switched conversations (e.g. `sample_claims.csv` row 2).
- The full `process_row` pipeline (schema validation, object_part repair,
  risk_flag normalization, hallucinated-image-ID filtering, CSV row
  construction) using a mocked Gemini response standing in for the live API.

## 3. Operational analysis

Computed from the actual dataset (`dataset/claims.csv` = 44 rows / 82
images, `dataset/sample_claims.csv` = 20 rows / 29 images):

### Model calls

| Stage | Calls |
|---|---|
| Evaluation (sample set x 2 strategies) | 20 x 2 = 40 |
| Final run (test set) | 44 |
| **Total** | **84** |

One call per claim row (all images for that claim go into the same request)
-- not one call per image. This is the main lever for keeping call count
low: a 3-image claim still costs 1 call, not 3.

### Images processed

29 (sample) + 82 (test) = 111 unique images. Counting each strategy run in
evaluation separately (since both reprocess the same images), total
image-loads across the full evaluation + final run = 29x2 + 82 = 140.

### Token usage (approximate)

Assumptions, all labeled because exact per-image tokenization depends on
resolution and the specific model version:

- System instruction: ~700 tokens (measured directly from `lib/prompt.py`).
- Per-claim user prompt (conversation + evidence text + history): ~500-700
  tokens, varies with conversation length.
- Each image (resized to max 1024px before sending): assumed ~700 tokens
  (a mid-range estimate; small/simple images cost less, large/detailed ones
  tile into more).
- Output JSON per call: ~150-300 tokens.

| Stage | Calls | Avg images/call | Approx input tokens | Approx output tokens |
|---|---|---|---|---|
| Eval (both strategies) | 40 | 1.45 | ~92,000 | ~10,000 |
| Final run | 44 | 1.86 | ~114,000 | ~11,000 |
| **Total** | **84** | -- | **~206,000 (~0.21M)** | **~21,000 (~0.02M)** |

### Cost estimate

This project is run on the **Gemini free tier** (no cost). For reference,
priced at Gemini 2.5 Flash's published paid rate ($0.30 / 1M input tokens,
$2.50 / 1M output tokens, as of mid-2026):

```
input:  0.206M x $0.30  = ~$0.062
output: 0.021M x $2.50  = ~$0.053
total:                  ~ $0.12
```

So even fully off the free tier, processing this entire dataset (eval +
final run combined) costs well under $1 -- the dataset is simply too small
for cost to be a meaningful constraint here. This estimate would scale
roughly linearly with claim volume in a production setting.

### Latency / runtime

Each Gemini call (with 1-2 images) is assumed to take ~3-8 seconds. With the
default `--sleep 4` between calls:

```
84 calls x (~5s call latency + 4s sleep) ~= 84 x 9s ~= 12-13 minutes
```

for the combined evaluation + final run.

### Rate limits (RPM/TPM) and reliability strategy

- The Gemini free tier commonly enforces single-digit-to-low-teens RPM
  limits depending on the model (check the live limit on your AI Studio
  dashboard -- it varies by model and account, and changes over time).
  `--sleep 4` (~15 calls/minute ceiling) is set conservatively close to
  that range; raise it if you see 429s.
- **Retry/backoff**: `model_client.call_model` retries up to 5 times with
  exponential backoff (3s, 6s, 12s, ...) on 429 (rate limit) and 5xx
  (transient server error) responses, and fails fast on anything else
  (e.g. a malformed request) rather than retrying something that can't
  succeed.
- **No caching layer** was added -- at this dataset size (111 images, 64
  unique claims), there's no repeated work to cache; each claim and image
  set is evaluated exactly once. A production version processing repeat
  claims or re-runs would benefit from caching on `(user_id, image_paths,
  user_claim)` to avoid re-paying for unchanged claims.
- **No batching API used** -- Gemini's batch endpoint (50% cheaper,
  processed within 24h) would be a good fit for the final test-set run if
  latency weren't a concern, but for a 44-row hackathon submission,
  synchronous calls with retry are simpler and fast enough (~5-10 min).
- **Failure isolation**: a failed call never drops a row or crashes the
  run -- `main.py` writes a `manual_review_required` fallback row for that
  claim and continues, so partial failures degrade gracefully instead of
  losing output.

## 4. How to reproduce these numbers

```powershell
python evaluation/main.py
```

This overwrites `evaluation/sample_metrics.json` with real field-accuracy
numbers from a live run. Update section 2 of this report with those results
before final submission.
