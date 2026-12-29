import json

import pytest

from placementprep.agent import analyse, parse_and_validate
from placementprep.llm import MockLLMClient
from placementprep.skills import extract_skills, match_skills


def test_extract_skills_uses_aliases():
    skills = extract_skills("Built ReactJS apps and REST APIs with NodeJS.")
    assert "React" in skills
    assert "REST APIs" in skills
    assert "Node.js" in skills


def test_match_skills_reports_gaps():
    match = match_skills("Python and Flask", "Python, React and TypeScript")
    assert match.matched_skills == ["Python"]
    assert set(match.missing_skills) == {"React", "TypeScript"}
    assert match.match_percentage == 33


def test_parse_and_validate_rejects_bad_schema():
    with pytest.raises(ValueError):
        parse_and_validate(json.dumps({"summary": "only this"}))


def test_analyse_with_mock_client():
    result = analyse(
        "Python, Flask, Docker",
        "Python, React, REST APIs",
        client=MockLLMClient(),
    )
    assert result["meta"]["mock_mode"] is True
    assert result["skill_match"]["matched_skills"] == ["Python"]
    assert len(result["analysis"]["seven_day_plan"]) == 7


def test_analyse_requires_both_inputs():
    with pytest.raises(ValueError):
        analyse("", "some job", client=MockLLMClient())
