# PlacementPrep AI

An honest LLM interview-preparation agent. Paste a resume and a job
description; it reports the real skill match, names the gaps plainly, and
builds a 7-day preparation plan — without inventing experience the candidate
does not have.

## Why this project exists

Most "AI resume tools" let the LLM guess everything, which leads to
hallucinated skills and fake confidence. PlacementPrep separates the work:

| Layer | What it does |
|---|---|
| **Deterministic skill tool** (`placementprep/skills.py`) | Extracts known skills (with aliases like ReactJS → React) from the resume and job description, then computes matched/missing skills and a match percentage. This is the ground truth. |
| **Context engineering** (`placementprep/prompts.py`) | Sends the LLM only the tool output plus trimmed resume/job text in labelled sections, with a strict system prompt: use only provided evidence, never invent experience, admit gaps. |
| **Prompt framework** | Versioned prompt (`PROMPT_VERSION`), fixed JSON output schema, and one few-shot example showing the expected honesty and style. |
| **Validation + repair** (`placementprep/agent.py`) | Parses and schema-validates the LLM's JSON. If it is invalid, one repair call asks the model to fix it instead of crashing. |
| **Evaluations** (`evals/run_evals.py`) | Checks schema validity, grounding against the tool, honesty (a missing skill must never appear as a strength), and plan completeness. |
| **Provider-agnostic LLM client** (`placementprep/llm.py`) | Any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, local Ollama) via environment variables. No vendor lock-in. |

## Architecture

```
resume + job description
        |
        v
[skill tool]  matched / missing skills, match %
        |
        v
[prompt builder]  system rules + tool output + trimmed texts + JSON schema
        |
        v
[LLM API]  structured JSON analysis
        |
        v
[validator]  schema check -> one repair call if invalid
        |
        v
summary, strengths, gaps, interview questions, 7-day plan, resume tip
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your API key
python app.py
```

Open http://127.0.0.1:5000 and paste a resume + job description.
Sample inputs are in `examples/`.

### Getting a free API key (Gemini)

1. Go to Google AI Studio → API keys → Create API key.
2. Put it in `.env` as `LLM_API_KEY`.
3. Set `LLM_MODEL` to a current Gemini model ID shown in AI Studio.

The default base URL is Gemini's OpenAI-compatible endpoint. To use another
provider, change `LLM_BASE_URL` and `LLM_MODEL` — no code changes needed.

### Demo mode without a key

```bash
MOCK_LLM=1 python app.py
```

Mock mode uses a clearly-labelled deterministic stand-in so the UI, tests,
and evaluations run offline. It is not a real model and says so in its output.

## Tests and evaluations

```bash
python -m pytest -q
MOCK_LLM=1 python evals/run_evals.py
```

## What I learned

- Grounding beats prompting alone: giving the LLM deterministic tool output
  stopped it from claiming skills the resume never mentioned.
- Structured output needs validation and a repair path; models occasionally
  return markdown fences or missing keys.
- Evaluations should check honesty and grounding, not just whether the
  response "looks good".
- Keeping the LLM behind an OpenAI-compatible interface made the provider
  swappable with three environment variables.

## Limitations

- Skill extraction uses a fixed taxonomy; unusual skills may be missed.
- Resume input is plain text (no PDF parsing yet).
- Match percentage is a simple overlap score, not a hiring prediction.

## Future improvements

- PDF resume parsing
- RAG over a question bank for interview questions
- Per-skill learning resources and progress tracking
