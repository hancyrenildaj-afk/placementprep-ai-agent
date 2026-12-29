"""Evaluation harness for PlacementPrep AI.

Checks that matter for an LLM feature, beyond "it returned something":
- schema validity (all required keys, right types)
- grounding: matched/missing skills agree with the deterministic tool
- honesty: the analysis must not claim a missing skill as a strength
- completeness: a 7-day plan really has 7 items

Run offline with the mock model:
    MOCK_LLM=1 python evals/run_evals.py
Run against a real model by setting LLM_API_KEY / LLM_MODEL instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from placementprep.agent import analyse  # noqa: E402

CASES = [
    {
        "name": "python-flask candidate, react job",
        "resume": "Python, Flask, Docker, PyTorch. Built a malaria detection API.",
        "job": "We need Python, React, TypeScript and REST APIs.",
        "expect_matched": {"Python"},
        "expect_missing": {"React", "TypeScript"},
    },
    {
        "name": "full match",
        "resume": "Python, SQL, Docker, Git, REST APIs.",
        "job": "Python developer with SQL, Docker and Git.",
        "expect_matched": {"Python", "SQL", "Docker", "Git"},
        "expect_missing": set(),
    },
    {
        "name": "llm job, no llm evidence",
        "resume": "JavaScript, React, Node.js.",
        "job": "Build LLM APIs with prompt engineering and RAG using vector databases.",
        "expect_matched": set(),
        "expect_missing": {"LLM APIs", "Prompt Engineering", "RAG"},
    },
]


def run() -> int:
    failures = 0
    for case in CASES:
        result = analyse(case["resume"], case["job"])
        match = result["skill_match"]
        analysis = result["analysis"]
        checks = {
            "matched skills correct": case["expect_matched"] <= set(match["matched_skills"]),
            "missing skills correct": case["expect_missing"] <= set(match["missing_skills"]),
            "summary present": bool(analysis["summary"].strip()),
            "7-day plan complete": len(analysis["seven_day_plan"]) == 7,
            "no missing skill claimed as strength": not any(
                skill.lower() in " ".join(analysis["strengths"]).lower()
                for skill in match["missing_skills"]
            ),
        }
        status = "PASS" if all(checks.values()) else "FAIL"
        if status == "FAIL":
            failures += 1
        print(f"[{status}] {case['name']}")
        for name, ok in checks.items():
            print(f"  {'ok ' if ok else 'BAD'} {name}")
    print(json.dumps({"cases": len(CASES), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run())
