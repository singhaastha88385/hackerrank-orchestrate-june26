# Multi-Modal Evidence Review -- solution

A Gemini-based pipeline that evaluates damage claims (car / laptop / package)
against submitted images, a claim conversation, user history, and minimum
evidence requirements, and produces `output.csv` matching the schema in
`problem_statement.md`.

## How it works

For each claim row:

1. Load the submitted images (resized to a max dimension of 1024px to keep
   token cost and request size predictable).
2. Look up the user's history in `user_history.csv` and the relevant minimum
   evidence requirements in `evidence_requirements.csv` for this `claim_object`.
3. Send everything -- system instructions, the claim conversation, the
   evidence requirements, the history context, and the images -- to Gemini in
   one call, constrained to a strict JSON schema (`lib/schema.py`) so the
   model can only return values from the allowed lists in the problem
   statement.
4. Post-process the response: coerce any off-list `object_part` value to
   `"unknown"`, drop hallucinated image IDs that weren't actually submitted,
   and normalize `risk_flags`.
5. Write one row to `output.csv` per claim, in the required column order.

If a call fails after retries (network error, malformed response, rate
limit exhausted), the row is **not dropped** -- a safe fallback row is
written instead (`claim_status=not_enough_information`,
`risk_flags=manual_review_required`), so one bad claim never crashes the run
or silently disappears from the output.

## Project layout

```
code/
  main.py              entry point -- run this for the real claims.csv
  lib/
    schema.py           allowed values + Pydantic structured-output schema
    data.py              CSV loading, evidence/history lookup, image loading
    prompt.py            system instruction + per-claim prompt builder
    model_client.py      Gemini call wrapper with retry/backoff
  evaluation/
    main.py              runs the pipeline on sample_claims.csv, compares
                          two strategies, scores against expected labels
  requirements.txt
  .env.example
```

## Setup

```powershell
# from the repo root, with your venv active
uv pip install -r code/requirements.txt
$env:GEMINI_API_KEY="your-real-key"
```

## Running

**Quick smoke test (recommended first)** -- 2 rows, so you can confirm the
key, images, and model all work before spending a full run's worth of calls:

```powershell
cd code
python main.py --input dataset/sample_claims.csv --output ../sample_test.csv --limit 2
```

**Full run on the real test set:**

```powershell
python main.py
```

This reads `dataset/claims.csv` (relative to the repo root) and writes
`output.csv` to the repo root. Override paths with `--input` / `--output` if
you want them elsewhere. `--sleep` controls the delay between calls (default
4s) -- raise it if you hit rate limits on the free tier.

## Evaluation

```powershell
python evaluation/main.py
```

Runs the full pipeline against `dataset/sample_claims.csv` (which has
expected outputs) twice: once with user history included in the prompt, once
without. This directly tests the problem statement's instruction that
history should add risk context but never override clear visual evidence --
if `claim_status` accuracy barely moves between the two runs, that's
evidence the system is appropriately images-first. Results are printed and
saved to `evaluation/sample_metrics.json`.

Use `--limit 5` for a quick check before committing to the full 20-row x
2-strategy run (40 calls).

## Design notes / known limitations

- **`object_part` isn't a single fixed enum** because the allowed values
  differ by `claim_object` (car vs laptop vs package). The schema accepts
  any string for this field and the code validates/repairs it against the
  correct per-object list after the call, rather than trying to encode a
  conditional enum into the JSON schema.
- **Evidence-requirement matching is intentionally not keyword-based.** The
  pipeline hands the model all evidence-requirement rows relevant to the
  claim's object type (general "all" rows + object-specific rows) and lets
  the model -- which has the actual images and conversation -- decide which
  rule applies, rather than guessing the issue family from text matching
  before the model even sees the images.
- **Images are resized to max 1024px** on the long edge before sending, to
  keep token cost and latency predictable. This is a tradeoff: very fine
  damage (hairline cracks) could theoretically need higher resolution.
  Raise `max_dim` in `lib/data.py` if accuracy on fine damage looks weak in
  evaluation.
- Rate limiting is handled with a fixed inter-call sleep (`--sleep`) plus
  exponential backoff retry on 429/5xx inside `model_client.py`, rather than
  a more sophisticated token-bucket scheme -- appropriate for this dataset's
  scale (under 100 images total), not necessarily for production volume.
