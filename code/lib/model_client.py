"""
model_client.py

Production Groq wrapper for claim evaluation.
Supports images, retries, JSON cleanup, and Pydantic validation.
"""

import os
import io
import json
import time
import base64

from groq import Groq

print("USING GROQ MODEL_CLIENT")

from .schema import ClaimAssessment
from .prompt import SYSTEM_INSTRUCTION


DEFAULT_MODEL = os.environ.get(
    "GROQ_MODEL",
    "meta-llama/llama-4-scout-17b-16e-instruct"
)

_client = None


def get_client() -> Groq:
    global _client

    if _client is None:
        _client = Groq(
            api_key=os.environ["GROQ_API_KEY"]
        )

    return _client


class ParsedResponse:
    def __init__(self, parsed):
        self.parsed = parsed


ALLOWED_RISK_FLAGS = {
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
}


def clean_json_response(response_text: str):

    response_text = response_text.strip()

    response_text = response_text.replace("```json", "")
    response_text = response_text.replace("```", "")

    start = response_text.find("{")
    end = response_text.rfind("}")

    if start != -1 and end != -1:
        response_text = response_text[start:end + 1]

    return response_text.strip()


def repair_output(data: dict):

    # -----------------
    # Repair issue_type
    # -----------------
    ISSUE_MAP = {
        "broken": "broken_part",
        "shattered": "glass_shatter",
        "glass_break": "glass_shatter",
        "damaged": "unknown",
    }

    if "issue_type" in data:
        value = str(data["issue_type"]).strip().lower()

        if value in ISSUE_MAP:
            data["issue_type"] = ISSUE_MAP[value]

    # -----------------
    # Repair object_part
    # -----------------
    PART_MAP = {
        "front bumper": "front_bumper",
        "rear bumper": "rear_bumper",
        "side mirror": "side_mirror",
        "left headlight": "left_headlight",
        "right headlight": "right_headlight",
        "headlight": "left_headlight",
        "door panel": "door",
    }

    if "object_part" in data:
        value = str(data["object_part"]).strip().lower()

        if value in PART_MAP:
            data["object_part"] = PART_MAP[value]

    # -----------------
    # Repair risk_flags
    # -----------------
    if "risk_flags" in data:

        fixed_flags = []

        for flag in data["risk_flags"]:
            if flag in ALLOWED_RISK_FLAGS:
                fixed_flags.append(flag)

        if not fixed_flags:
            fixed_flags = ["manual_review_required"]

        data["risk_flags"] = fixed_flags

    defaults = {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Unable to determine.",
        "claim_status_justification": "Model output incomplete.",
        "supporting_image_ids": [],
        "valid_image": False,
        "severity": "unknown",
    }

    for k, v in defaults.items():
        if k not in data:
            data[k] = v

    return data




def call_model(
    user_prompt: str,
    images: list,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
):

    client = get_client()

    delay = 3
    last_error = None

    for attempt in range(max_retries):

        try:

            content = [
                {
                    "type": "text",
                    "text": user_prompt
                }
            ]

            for img in images:

                buffer = io.BytesIO()
                img.save(buffer, format="JPEG")

                encoded = base64.b64encode(
                    buffer.getvalue()
                ).decode()

                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encoded}"
                        }
                    }
                )

            completion = client.chat.completions.create(

                model=model,

                temperature=0.1,

                

                messages=[
                    {
                        "role": "system",
                        "content":
                        SYSTEM_INSTRUCTION
                        +
                        """

Return ONLY a JSON object.

Do NOT explain anything.
Do NOT use markdown.
Do NOT use ```json.
Do NOT add text before or after JSON.

Every key and every string value MUST be enclosed in double quotes.

The output must begin with:

{

and end with:

}

Output exactly one JSON object.

You MUST provide ALL fields:

evidence_standard_met
evidence_standard_met_reason
risk_flags
issue_type
object_part
claim_status
claim_status_justification
supporting_image_ids
valid_image
severity
"""
                    },

                    {
                        "role": "user",
                        "content": content
                    }
                ]
            )
            response_text = completion.choices[0].message.content

            import json

            data = json.loads(response_text)

            print("\nRAW MODEL OUTPUT:")
            print(response_text)
            print()

            response_text = clean_json_response(
                response_text
            )

            data = json.loads(response_text)

            data = repair_output(data)

            parsed = ClaimAssessment.model_validate(
                data
            )

            return ParsedResponse(parsed)

        except Exception as e:

            print("\nERROR:")
            print(type(e))
            print(e)
            print()

            last_error = e

            msg = str(e)

            is_rate_limit = (
                "429" in msg
                or "rate limit" in msg.lower()
            )

            is_transient = (
                "500" in msg
                or "503" in msg
                or "timeout" in msg.lower()
            )

            if attempt == max_retries - 1 or not (
                is_rate_limit or is_transient
            ):
                raise

            print(
                f"Retrying after error: {msg[:100]}"
            )

            time.sleep(delay)

            delay *= 2

    raise last_error