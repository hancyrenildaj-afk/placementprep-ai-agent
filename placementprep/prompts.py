"""Prompt framework for PlacementPrep AI.

Prompt design choices demonstrated here:
1. A strict system role with grounding rules (never invent experience).
2. Context engineering: only the deterministic tool output plus trimmed
   resume/job text is sent, in clearly labelled sections.
3. A fixed JSON output schema so the result can be validated and evaluated.
4. One few-shot example showing the expected style and honesty about gaps.
"""

from __future__ import annotations

import json

from .skills import SkillMatch

PROMPT_VERSION = "v1.0"

SYSTEM_PROMPT = """You are PlacementPrep AI, an honest interview-preparation coach for students.

Rules you must follow:
- Use ONLY the resume, job description, and skill-tool output provided.
- Never invent projects, internships, skills, scores, or experience.
- If a required skill is missing from the resume, say so plainly and suggest
  a small way to learn it. Do not pretend the candidate already has it.
- Be specific and practical. Prefer concrete next steps over generic advice.
- Return ONLY valid JSON matching the schema in the user message.
  No markdown fences, no commentary outside the JSON.
"""

OUTPUT_SCHEMA = {
    "summary": "2-3 sentence honest summary of fit",
    "strengths": ["strength grounded in the resume"],
    "gaps": [{"skill": "missing skill", "how_to_close": "small concrete step"}],
    "interview_questions": ["question the interviewer may ask, based on the job"],
    "seven_day_plan": ["one focused task per day, 7 items"],
    "resume_tip": "one specific improvement to the resume for this job",
}

FEW_SHOT_EXAMPLE = {
    "summary": "The candidate matches the Python and Flask requirements through a deployed project, but has no evidence of React experience yet.",
    "strengths": ["Built and deployed a Flask API with Docker"],
    "gaps": [
        {
            "skill": "React",
            "how_to_close": "Build a one-page React app that calls your existing Flask API and deploy it.",
        }
    ],
    "interview_questions": ["How does your Flask API handle invalid input?"],
    "seven_day_plan": [
        "Day 1: Revise Python basics",
        "Day 2: Practise REST API questions",
        "Day 3: Learn React components and props",
        "Day 4: Build a small React page",
        "Day 5: Connect React to a Flask API",
        "Day 6: Mock interview practice",
        "Day 7: Revise weak topics",
    ],
    "resume_tip": "Add the live demo link and one measurable result to each project.",
}


def _trim(text: str, limit: int = 6000) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + "\n[trimmed]"


def build_messages(resume_text: str, job_description: str, match: SkillMatch) -> list[dict]:
    user_prompt = f"""Analyse this candidate for the job below.

<skill_tool_output>
{json.dumps(match.to_dict(), indent=2)}
</skill_tool_output>

<resume>
{_trim(resume_text)}
</resume>

<job_description>
{_trim(job_description)}
</job_description>

Return JSON with exactly this schema:
{json.dumps(OUTPUT_SCHEMA, indent=2)}

Example of the expected style (do not copy its content):
{json.dumps(FEW_SHOT_EXAMPLE, indent=2)}
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_repair_messages(bad_output: str) -> list[dict]:
    """Ask the model to repair invalid JSON once, instead of crashing."""
    return [
        {"role": "system", "content": "You repair JSON. Return only valid JSON."},
        {
            "role": "user",
            "content": (
                "Rewrite the following as valid JSON with exactly this schema:\n"
                f"{json.dumps(OUTPUT_SCHEMA, indent=2)}\n\n"
                f"Text to repair:\n{bad_output[:6000]}"
            ),
        },
    ]
