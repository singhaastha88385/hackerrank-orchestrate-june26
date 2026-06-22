"""
main.py

Entry point: reads dataset/claims.csv, evaluates each claim with the
Gemini-based pipeline, and writes output.csv with the required schema from
problem_statement.md.

Usage:
    python main.py                                  # full run on dataset/claims.csv
    python main.py --limit 5                         # quick test on first 5 rows
    python main.py --input dataset/sample_claims.csv --output sample_predictions.csv

Requires GEMINI_API_KEY to be set in the environment (see ../README.md).
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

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
from lib.schema import OBJECT_PART_VALUES, repair_object_part, repair_risk_flags

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def repo_root() -> str:
    # this file lives in <repo>/code/main.py -> repo root is one level up
    return str(Path(__file__).resolve().parent.parent)


def _fallback_row(row: dict, reason: str) -> dict:
    """A safe row to write when the model call fails or returns something
    unusable, so one bad claim never crashes the whole run or silently
    drops a row from output.csv."""
    return {
         "user_id": row["user_id"],
        "image_paths": row["image_paths"],
        "user_claim": row["user_claim"],
        "claim_object": row["claim_object"],

        "evidence_standard_met": "false",
        "evidence_standard_met_reason": reason,

        "risk_flags":
            "manual_review_required;model_failure",

        "issue_type": "unknown",
        "object_part": "unknown",

        "claim_status":
            "not_enough_information",

        "claim_status_justification":
            "Automated review failed and this claim requires manual review.",

        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }


def process_row(row: dict, requirements: list, history: dict, root: str) -> dict:
    claim_object = row["claim_object"].strip()

    # Extract image paths and IDs
    image_rel_paths, image_ids = get_image_ids(row["image_paths"])

    images = []
    for p in image_rel_paths:
        try:
            img = load_and_resize_image(root, p)
            if img is not None:
                images.append(img)
        except Exception:
            pass

    evidence_rows = find_evidence_requirement(requirements, claim_object)
    history_row = history.get(row["user_id"])

    user_prompt = build_user_prompt(
        claim_object,
        row["user_claim"],
        image_ids,
        evidence_rows,
        history_row
    )

    response = call_model(user_prompt, images)
    parsed = response.parsed

    # Schema parsing failed
    if parsed is None:
        return _fallback_row(
            row,
            "Model response did not match the required schema."
        )

    # Repair fields
    object_part = repair_object_part(
        claim_object,
        getattr(parsed, "object_part", "unknown")
    )

    risk_flags = repair_risk_flags(
        getattr(parsed, "risk_flags", [])
    )

    # Remove hallucinated image IDs and duplicates
    supporting_ids = []
    seen = set()

    for img_id in getattr(parsed, "supporting_image_ids", []) or []:
        if img_id in image_ids and img_id not in seen:
            supporting_ids.append(img_id)
            seen.add(img_id)

    # Safe defaults
    issue_type = getattr(parsed, "issue_type", "unknown")
    claim_status = getattr(parsed, "claim_status", "not_enough_information")
    severity = getattr(parsed, "severity", "unknown")

    evidence_standard_met = bool(
        getattr(parsed, "evidence_standard_met", False)
    )

    return {
        "user_id": row["user_id"],
        "image_paths": row["image_paths"],
        "user_claim": row["user_claim"],
        "claim_object": claim_object,

        "evidence_standard_met":
            str(evidence_standard_met).lower(),

        "evidence_standard_met_reason":
            getattr(parsed, "evidence_standard_met_reason", ""),

        "risk_flags":
            ";".join(risk_flags) if risk_flags else "none",

        "issue_type":
            issue_type,

        "object_part":
            object_part,

        "claim_status":
            claim_status,

        "claim_status_justification":
            getattr(parsed, "claim_status_justification", ""),

        "supporting_image_ids":
            ";".join(supporting_ids)
            if supporting_ids else "none",

        "valid_image":
            str(
                bool(
                    getattr(parsed, "valid_image", False)
                )
            ).lower(),

        "severity":
            severity,
    }

def main():
    print("INSIDE MAIN FUNCTION")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="dataset/claims.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=4.0)

    args = parser.parse_args()

    root = repo_root()

    input_path = args.input if os.path.isabs(args.input) else os.path.join(root, args.input)
    output_path = args.output if os.path.isabs(args.output) else os.path.join(root, args.output)

    rows = load_csv(input_path)

    if args.limit:
        rows = rows[:args.limit]

    requirements = load_evidence_requirements(
        os.path.join(root, "dataset", "evidence_requirements.csv")
    )

    history = load_user_history(
        os.path.join(root, "dataset", "user_history.csv")
    )

    print("ROWS LOADED:", len(rows))
    print("INPUT PATH:", input_path)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for i, row in enumerate(rows):
            print(f"[{i+1}/{len(rows)}] user={row['user_id']} object={row['claim_object']}")

            try:
                result = process_row(row, requirements, history, root)
            except Exception as e:
                print("ERROR:", e)
                result = _fallback_row(row, str(e))

            writer.writerow(result)
            f.flush()

            if i < len(rows) - 1:
                time.sleep(args.sleep)


if __name__ == "__main__":
    main()
