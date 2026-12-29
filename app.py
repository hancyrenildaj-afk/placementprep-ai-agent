"""Flask web app for PlacementPrep AI."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request

from placementprep.agent import analyse
from placementprep.llm import LLMError

load_dotenv()

app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PlacementPrep AI</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 880px; padding: 0 1rem; }
    textarea { width: 100%; min-height: 150px; margin: .4rem 0 1rem; }
    button { padding: .7rem 1.4rem; font-size: 1rem; cursor: pointer; }
    pre { background: #111; color: #eee; padding: 1rem; overflow-x: auto; border-radius: 8px; }
    .note { color: #555; }
  </style>
</head>
<body>
  <h1>PlacementPrep AI</h1>
  <p class="note">Paste your resume text and a job description. A deterministic
  skill tool grounds the match first, then an LLM builds your preparation plan.</p>
  <label>Resume text<textarea id="resume"></textarea></label>
  <label>Job description<textarea id="job"></textarea></label>
  <button id="go">Analyse</button>
  <pre id="out">Your result will appear here.</pre>
  <script>
    document.getElementById('go').onclick = async () => {
      const out = document.getElementById('out');
      out.textContent = 'Analysing...';
      const res = await fetch('/analyse', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          resume_text: document.getElementById('resume').value,
          job_description: document.getElementById('job').value
        })
      });
      out.textContent = JSON.stringify(await res.json(), null, 2);
    };
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "mock_mode": os.getenv("MOCK_LLM") == "1"})


@app.post("/analyse")
def analyse_route():
    payload = request.get_json(silent=True) or {}
    try:
        result = analyse(
            payload.get("resume_text", ""),
            payload.get("job_description", ""),
        )
    except (ValueError, LLMError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
