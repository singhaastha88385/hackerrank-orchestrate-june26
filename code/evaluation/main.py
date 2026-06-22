"""
evaluation/main.py

Evaluates the claim-review pipeline against dataset/sample_claims.csv (which
has expected outputs) and compares two prompting strategies:

  - "with_history"    : the full prompt, including user claim history. This
                         is the strategy used for the final output.csv.
  - "without_history"  : identical prompt, but with the user-history section
                         removed entirely.

This comparison directly tests the problem statement's core instruction:
"User history can add risk context, but should not override clear visual
evidence by itself." If claim_status accuracy barely changes between the two
strategies, that's evidence the system is appropriately images-first rather
than history-driven -- while risk_flags coverage (e.g. user_history_risk)
should drop in the without_history run, showing history's actual job is risk
context, not decision-making.

Usage:
    python evaluation/main.py                 # full sample set (20 rows x 2 strategies)
    python evaluation/main.py --limit 5        # quick smoke test
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lib.data import (
    load_csv,
    load_user_history,
    load_evidence_requirements,
    find_evidence_requirement,
    get_image_ids,
    load_and_resize_image,
)
from lib.prompt import build_user_prompt
from lib.model_client import call_model
from lib.schema import repair_object_part, repair_risk_flags

FIELDS_TO_SCORE = [
    "evidence_standard_met", "issue_type", "object_part",
    "claim_status", "valid_image", "severity",
]


def repo_root() -> str:
    return str(Path(__file__).resolve().parent.parent.parent)


def run_strategy(rows, requirements, history, root, include_history, sleep_s, label):
    predictions = []
    for i, row in enumerate(rows):
        claim_object = row["claim_object"].strip()
        image_rel_paths, image_ids = get_image_ids(row["image_paths"])
        images = [load_and_resize_image(root, p) for p in image_rel_paths]
        evidence_rows = find_evidence_requirement(requirements, claim_object)
        history_row = history.get(row["user_id"]) if include_history else None

        prompt = build_user_prompt(claim_object, row["user_claim"], image_ids, evidence_rows, history_row)
        try:
            response = call_model(prompt, images)
            parsed = response.parsed
        except Exception as e:
            print(f"  [{label} {i + 1}/{len(rows)}] ERROR: {e}")
            parsed = None

        if parsed is not None:
            print(f"  [{label} {i + 1}/{len(rows)}] claim_status={parsed.claim_status}")
        predictions.append(parsed)
        if i < len(rows) - 1:
            time.sleep(sleep_s)
    return predictions


def score(rows, predictions):
    correct = defaultdict(int)
    total = defaultdict(int)
    for row, pred in zip(rows, predictions):
        if pred is None:
            for f in FIELDS_TO_SCORE:
                total[f] += 1
            continue
        object_part = repair_object_part(row["claim_object"].strip(), pred.object_part)
        risk_flags = repair_risk_flags(pred.risk_flags)
        pred_dict = {
            "evidence_standard_met": str(pred.evidence_standard_met).lower(),
            "issue_type": pred.issue_type,
            "object_part": object_part,
            "claim_status": pred.claim_status,
            "valid_image": str(pred.valid_image).lower(),
            "severity": pred.severity,
        }
        for f in FIELDS_TO_SCORE:
            total[f] += 1
            expected = row[f].strip().lower()
            actual = str(pred_dict[f]).strip().lower()
            if expected == actual:
                correct[f] += 1
        # track risk_flags coverage separately (set-overlap, not exact match,
        # since order doesn't matter and partial overlap is still useful signal)
        expected_flags = set(x.strip().lower() for x in row["risk_flags"].split(";") if x.strip())
        actual_flags = set(x.lower() for x in risk_flags)
        total["risk_flags_jaccard"] += 1
        union = expected_flags | actual_flags
        inter = expected_flags & actual_flags
        correct["risk_flags_jaccard"] += (len(inter) / len(union)) if union else 1.0

    return {f: correct[f] / total[f] if total[f] else 0.0 for f in total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=4.0)
    args = parser.parse_args()

    root = repo_root()
    rows = load_csv(os.path.join(root, "dataset", "sample_claims.csv"))
    if args.limit:
        rows = rows[: args.limit]

    requirements = load_evidence_requirements(os.path.join(root, "dataset", "evidence_requirements.csv"))
    history = load_user_history(os.path.join(root, "dataset", "user_history.csv"))

    print(f"=== Strategy A: with_history ({len(rows)} sample rows) ===")
    preds_with = run_strategy(rows, requirements, history, root, True, args.sleep, "with_history")
    scores_with = score(rows, preds_with)

    print(f"\n=== Strategy B: without_history ({len(rows)} sample rows) ===")
    preds_without = run_strategy(rows, requirements, history, root, False, args.sleep, "without_history")
    scores_without = score(rows, preds_without)

    print("\n=== Field accuracy: with_history vs without_history ===")
    for f in sorted(scores_with.keys()):
        print(f"{f:30s} with_history={scores_with[f]:.2%}   without_history={scores_without.get(f, 0):.2%}")

    out = {"n_rows": len(rows), "with_history": scores_with, "without_history": scores_without}
    out_path = os.path.join(os.path.dirname(__file__), "sample_metrics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved metrics to {out_path}")
    print("Paste these numbers into evaluation/evaluation_report.md under 'Metrics on sample_claims.csv'.")


if __name__ == "__main__":
    main()
