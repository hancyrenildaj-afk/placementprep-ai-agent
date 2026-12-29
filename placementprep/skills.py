"""Deterministic skill-extraction tool.

The LLM is good at explanation and planning, but it should not be the only
source of truth for skill matching. This small tool extracts known skills from
the resume and job description first; its output is then passed to the LLM as
grounded context.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

# Canonical skill -> aliases that may appear in resumes/job descriptions.
SKILL_TAXONOMY: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript", "ts"),
    "React": ("react", "reactjs", "react.js"),
    "Next.js": ("next.js", "nextjs"),
    "Node.js": ("node.js", "nodejs", "node"),
    "Flask": ("flask",),
    "FastAPI": ("fastapi",),
    "REST APIs": ("rest api", "rest apis", "restful"),
    "SQL": ("sql", "mysql", "postgresql", "postgres"),
    "MongoDB": ("mongodb", "mongo"),
    "Docker": ("docker", "containerisation", "containerization"),
    "Git": ("git", "github"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "cnn", "cnns"),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "Computer Vision": ("computer vision", "opencv"),
    "LLM APIs": ("llm api", "llm apis", "openai api", "gemini api", "groq"),
    "Prompt Engineering": ("prompt engineering", "prompt design"),
    "RAG": ("rag", "retrieval augmented generation", "retrieval-augmented generation"),
    "LangChain": ("langchain",),
    "Vector Databases": ("vector database", "vector db", "pinecone", "chromadb", "faiss"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure",),
    "GCP": ("gcp", "google cloud"),
    "Testing": ("pytest", "unit testing", "testing"),
    "DSA": ("data structures", "algorithms", "dsa"),
}


@dataclass(frozen=True)
class SkillMatch:
    resume_skills: list[str]
    job_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    match_percentage: int

    def to_dict(self) -> dict:
        return asdict(self)


def _contains_alias(text: str, alias: str) -> bool:
    """Match an alias on word-ish boundaries, allowing dots/plus signs."""
    pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def extract_skills(text: str) -> list[str]:
    lowered = text.lower()
    return [
        skill
        for skill, aliases in SKILL_TAXONOMY.items()
        if any(_contains_alias(lowered, alias) for alias in aliases)
    ]


def match_skills(resume_text: str, job_description: str) -> SkillMatch:
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)
    matched = [skill for skill in job_skills if skill in resume_skills]
    missing = [skill for skill in job_skills if skill not in resume_skills]
    percentage = round(100 * len(matched) / len(job_skills)) if job_skills else 0
    return SkillMatch(
        resume_skills=resume_skills,
        job_skills=job_skills,
        matched_skills=matched,
        missing_skills=missing,
        match_percentage=percentage,
    )
