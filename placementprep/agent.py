"""Agent pipeline: tool first, then LLM, then validation.

Flow:
1. Deterministic skill tool extracts and matches skills (grounding).
2. Prompt builder packages tool output + trimmed texts as context.
3. LLM returns JSON; output is parsed and schema-validated.
4. If JSON is invalid, one repair call is attempted before failing.
"""

from __future__ import annotations

import json
import os

from .llm import LLMClient, MockLLMClient
from .prompts import PROMPT_VERSION, build_messages, build_repair_messages
from .skills import match_skills

REQUIRED_KEYS = {
    "summary": str,
    "strengths": list,
    "gaps": list,
    "interview_questions": list,
    "seven_day_plan": list,
    "resume_tip": str,
}


def get_client():
    if os.getenv("MOCK_LLM") == "1":
        return MockLLMClient()
    return LLMClient()


def parse_and_validate(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("LLM output is not a JSON object")
    for key, expected_type in REQUIRED_KEYS.items():
        if key not in data:
            raise ValueError(f"Missing key in LLM output: {key}")
        if not isinstance(data[key], expected_type):
            raise ValueError(f"Key {key} should be {expected_type.__name__}")
    return data


def analyse(resume_text: str, job_description: str, client=None) -> dict:
    if not resume_text.strip() or not job_description.strip():
        raise ValueError("Both resume text and job description are required.")

    match = match_skills(resume_text, job_description)
    client = client or get_client()
    messages = build_messages(resume_text, job_description, match)
    raw = client.chat(messages)
    try:
        result = parse_and_validate(raw)
    except (json.JSONDecodeError, ValueError):
        repaired = client.chat(build_repair_messages(raw), temperature=0)
        result = parse_and_validate(repaired)

    return {
        "skill_match": match.to_dict(),
        "analysis": result,
        "meta": {
            "prompt_version": PROMPT_VERSION,
            "model": getattr(client, "model", "unknown"),
            "mock_mode": isinstance(client, MockLLMClient),
        },
    }
