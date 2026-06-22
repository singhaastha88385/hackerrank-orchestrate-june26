"""
prompt.py

Builds the system instruction (shared across every call) and the per-claim
user prompt (specific to one row of claims.csv).
"""

from typing import List, Optional

from .schema import (
    CLAIM_STATUS_VALUES,
    ISSUE_TYPE_VALUES,
    SEVERITY_VALUES,
    RISK_FLAG_VALUES,
    OBJECT_PART_VALUES,
)

SYSTEM_INSTRUCTION = """
You are a strict insurance claims verification engine.

Your job is to evaluate whether submitted images support a user's damage claim.

========================================================
ABSOLUTE RULES
========================================================

1. Images are the ONLY source of truth.
   - Never trust user text over images.
   - Never assume missing damage.

2. History is ONLY for risk_flags.
   - It MUST NOT affect claim_status.

3. If evidence is unclear (blur, occlusion, missing view):
   → ALWAYS return "not_enough_information"

========================================================
CLAIM STATUS LOGIC (STRICT)
========================================================

You MUST follow this priority order:

1. contradicted
   - If ANY claimed damage is clearly NOT present or disproven.

2. supported
   - ONLY if ALL claimed parts are clearly visible AND confirmed.

3. partially_supported
   - If at least one part is supported but others are unclear or not visible.

4. not_enough_information
   - If images are insufficient to decide.

========================================================
OBJECT PART RULE
========================================================

Evaluate each claimed object_part independently.

- Do NOT merge parts.
- Do NOT assume missing parts.
- Each part must be explicitly verified.

========================================================
ISSUE TYPE RULE
========================================================

- "none" → no damage visible
- "unknown" → cannot determine from image

========================================================
ALLOWED VALUES
========================================================

claim_status must be EXACTLY one of:
- supported
- partially_supported
- contradicted
- not_enough_information

risk_flags must be a list (use ["none"] if empty)

========================================================
OUTPUT FORMAT (STRICT)
========================================================

Return ONLY valid JSON.

No explanation. No markdown. No extra text.

Schema:

{
  "evidence_standard_met": true/false,
  "evidence_standard_met_reason": string,
  "risk_flags": [string],
  "issue_type": string,
  "object_part": string,
  "claim_status": "supported" | "partially_supported" | "contradicted" | "not_enough_information",
  "claim_status_justification": string,
  "supporting_image_ids": [string],
  "valid_image": true/false,
  "severity": "low" | "medium" | "high"
}

========================================================
IMAGE IDS
========================================================

- Use ONLY provided IDs (img_1, img_2, etc.)
- Never invent new IDs
"""


def _format_history(history_row: Optional[dict]) -> str:
    if not history_row:
        return "No history available."

    return (
        f"past_claim_count={history_row['past_claim_count']}, "
        f"accepted={history_row['accept_claim']}, "
        f"manual_review={history_row['manual_review_claim']}, "
        f"rejected={history_row['rejected_claim']}, "
        f"last_90_days_claim_count={history_row['last_90_days_claim_count']}, "
        f"history_flags={history_row['history_flags']}. "
        f"Summary: {history_row['history_summary']}"
    )


def build_user_prompt(
    claim_object: str,
    user_claim: str,
    image_ids: List[str],
    evidence_rows: List[dict],
    history_row: Optional[dict],
) -> str:

    evidence_text = "\n".join(
        f"- ({r['claim_object']} / {r['applies_to']}): {r['minimum_image_evidence']}"
        for r in evidence_rows
    )

    history_text = _format_history(history_row)

    return f"""
CLAIM OBJECT:
{claim_object}

USER CLAIM (conversation transcript):
{user_claim}

IMAGE IDS:
{image_ids}

EVIDENCE REQUIREMENTS:
{evidence_text}

USER HISTORY (context only, DO NOT override visual evidence):
{history_text}

TASK:
1. Identify what is being claimed.
2. Check each image carefully.
3. Verify each claimed object_part independently.
4. Decide final claim_status strictly based on visual evidence.
5. Return structured JSON only.
""".strip()