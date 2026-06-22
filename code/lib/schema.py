"""
schema.py

Allowed values and the structured-output schema for the Multi-Modal Evidence
Review system. The allowed-value lists are copied verbatim from the "Allowed
values" section of problem_statement.md -- if the spec ever changes, this is
the only file that needs to change.
"""

from typing import List, Literal
from pydantic import BaseModel, Field

# ---- Allowed value lists (verbatim from problem_statement.md) ----

ClaimStatus = Literal["supported", "contradicted", "not_enough_information"]

IssueType = Literal[
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
]

Severity = Literal["none", "low", "medium", "high", "unknown"]

RiskFlag = Literal[
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
    "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image", "text_instruction_present",
    "user_history_risk", "manual_review_required",
]

# Plain python lists derived from the Literal aliases above, for use in prompt
# text and post-hoc validation (Literal.__args__ is the standard way to get
# the values back out of a typing.Literal at runtime).
CLAIM_STATUS_VALUES: List[str] = list(ClaimStatus.__args__)
ISSUE_TYPE_VALUES: List[str] = list(IssueType.__args__)
SEVERITY_VALUES: List[str] = list(Severity.__args__)
RISK_FLAG_VALUES: List[str] = list(RiskFlag.__args__)

# object_part is conditional on claim_object, so it can't be a single Literal
# in the schema below -- it's validated against this dict after the call.
OBJECT_PART_VALUES = {
    "car": [
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
    ],
    "laptop": [
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base",
        "body", "unknown",
    ],
    "package": [
        "box", "package_corner", "package_side", "seal", "label", "contents",
        "item", "unknown",
    ],
}


# ---- Structured output schema passed to Gemini's response_schema ----

class ClaimAssessment(BaseModel):
    evidence_standard_met: bool = Field(
        default=False,
        description="True if the submitted image set is sufficient to evaluate the claim."
    )

    evidence_standard_met_reason: str = Field(
        default="",
        description="One or two short sentences explaining the evidence decision."
    )

    risk_flags: List[RiskFlag] = Field(
        default_factory=list,
        description="Applicable risk flags. Use exactly ['none'] if no risk flags apply."
    )

    issue_type: IssueType = "unknown"

    object_part: str = Field(
        default="unknown",
        description=(
            "The relevant object part. Must be one of the allowed object_part values "
            "for the given claim_object."
        )
    )

    claim_status: ClaimStatus = "not_enough_information"

    claim_status_justification: str = Field(
        default="",
        description="Concise, image-grounded explanation. Reference image IDs where helpful."
    )

    supporting_image_ids: List[str] = Field(
        default_factory=list,
        description="Image IDs supporting the decision."
    )

    valid_image: bool = Field(
        default=False,
        description="True if the image set is usable for automated review."
    )

    severity: Severity = "unknown"


def repair_object_part(claim_object: str, object_part: str) -> str:
    """Coerce object_part to the allowed list for this claim_object, falling
    back to 'unknown' rather than letting an off-list value leak into output.csv."""
    allowed = OBJECT_PART_VALUES.get(claim_object, ["unknown"])
    return object_part if object_part in allowed else "unknown"


def repair_risk_flags(risk_flags: List[str]) -> List[str]:
    """Normalize risk_flags: never empty, and drop the redundant 'none' if
    other real flags are also present."""
    flags = list(risk_flags) if risk_flags else ["none"]
    if len(flags) > 1 and "none" in flags:
        flags = [f for f in flags if f != "none"]
    return flags
