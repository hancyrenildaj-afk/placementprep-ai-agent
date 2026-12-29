"""LLM client using any OpenAI-compatible chat-completions endpoint.

Works with Gemini (OpenAI-compatible endpoint), Groq, OpenRouter, or a local
Ollama server by changing three environment variables. No vendor SDK needed.
"""

from __future__ import annotations

import json
import os

import requests


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (
            base_url
            or os.getenv(
                "LLM_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            )
        ).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "")
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        if not self.configured:
            raise LLMError(
                "LLM is not configured. Set LLM_API_KEY and LLM_MODEL "
                "(see .env.example), or run with MOCK_LLM=1 for the demo mode."
            )
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise LLMError(f"LLM request failed ({response.status_code}): {response.text[:300]}")
        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {json.dumps(data)[:300]}") from exc


class MockLLMClient:
    """Deterministic stand-in so tests and the UI demo run without an API key.

    This is clearly a mock: it never pretends to be a real model. It exists so
    the prompt/tool/evaluation pipeline can be tested offline.
    """

    configured = True
    model = "mock"

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        return json.dumps(
            {
                "summary": "Mock mode: pipeline works. Add a real API key for a genuine LLM analysis.",
                "strengths": ["Skills detected by the deterministic tool are listed in the match panel."],
                "gaps": [
                    {
                        "skill": "See missing skills",
                        "how_to_close": "Pick the first missing skill and build one small project with it.",
                    }
                ],
                "interview_questions": ["Explain your strongest project end to end."],
                "seven_day_plan": [f"Day {day}: focused practice" for day in range(1, 8)],
                "resume_tip": "Add live links and measurable results to each project.",
            }
        )
