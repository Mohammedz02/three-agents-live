# Three agents, live

Ask any question and watch three LLM agents answer it together, one step at a time:

1. **Researcher** searches the web and lists facts, each with its link.
2. **Writer** has no tools. It writes a short note using only those facts.
3. **Checker** recalculates the figures in Python, checks claims on the web, and approves the note or sends it
   back to the Writer with corrections (two corrections at most).

The agents share one state object, run by [LangGraph](https://github.com/langchain-ai/langgraph). The web page shows
every step: which agent is working, what the model receives, each tool call and result, and which fields of the
shared state were read or changed (old → new). Everything on screen comes from the model or a tool.

```
START → researcher → writer → checker ─┬─ approved, or 2 corrections done → END
                       ▲               │
                       └── rejected ───┘
```

## Documents

- [Presentation slides (PDF)](docs/presentation.pdf)
- [Synthesis report (PDF)](docs/report.pdf), built from [docs/report.md](docs/report.md) with
  `pandoc report.md -o report.pdf --pdf-engine=xelatex` (run inside `docs/`)

## Requirements

- Python 3.10 or newer
- An internet connection
- An API key for a model that speaks the OpenAI chat format. A free Gemini key works:
  https://aistudio.google.com/apikey

## Install

**Linux or macOS**

```bash
git clone https://github.com/Mohammedz02/three-agents-live.git
cd three-agents-live
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/Mohammedz02/three-agents-live.git
cd three-agents-live
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then open `.env` in a text editor and replace `paste-your-key-here` with your key.

## Check the install (offline)

```bash
python tests/test_offline.py
```

This needs no key and no internet. It runs the whole graph with a scripted fake model (the Checker rejects once,
then approves), and checks key switching, the Python filter and the recording names. Expected last line:
`All offline checks passed.`

## Run

```bash
python app.py
```

Open http://127.0.0.1:8000, type a question and press **Run the agents**.

- With **Step by step** on (the default), press **Next** or → to go forward one event, **Back** or ← to go back,
  and **Play** or space to step automatically.
- **Plant an error in the first draft** makes a second prompt change one detail of the first draft, to test
  whether the Checker catches it. The page says when this happens.
- Each finished run is saved in `runs/`. Pick it under **Replay a recording** to watch it again without internet.

## Reproduce the demo

1. Start the server: `python app.py`
2. In the page, enter
   `How many days are there between 1 January 2026 and 14 July 2026, and what fraction of the year is that?`
3. Tick **Plant an error in the first draft**, press **Run the agents**, then step through with →.

What to expect: the Researcher searches the web; the Writer's draft gets one wrong figure planted; the Checker
recalculates in Python, rejects the note and says why; the Writer fixes it; the Checker approves. Model answers
vary from run to run, so the exact text and number of steps will differ.

Without the page, the same run streams as JSON lines:

```bash
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many days are there between 1 January 2026 and 14 July 2026?", "plant_error": true}'
```

## Configuration (`.env`)

| Variable | Meaning |
|---|---|
| `PROVIDER` | `gemini` (default), `groq`, `openai`, or `custom` |
| `API_KEY` | Your key. Several keys can be separated by commas: when one reaches its quota, the next one is used |
| `MODEL` | Optional for Gemini (default `gemini-2.5-flash`) and Groq; required for `openai` and `custom` |
| `BASE_URL` | Only for `custom`: any OpenAI-compatible endpoint |

Restart `python app.py` after changing `.env`.

## Files

| File | Role |
|---|---|
| `agents.py` | Prompts, the ReAct loop each agent runs, the LangGraph graph |
| `tools.py` | Web search, page reader, restricted Python |
| `llm.py` | Provider choice, retries, rate limits, switching keys |
| `app.py` | Local web server, live streaming, recordings |
| `index.html` | The page: diagram, step-by-step view, shared state |
| `tests/test_offline.py` | Checks that run without a key or internet |

## Good to know

- **Python safety:** the Checker's code is accepted only if it is plain calculation (a short list of imports, no
  files, no `open`, `exec`, `getattr` or `_private` attributes). It runs in a separate process with an 8-second
  limit and without the API key. This is a filter, not a full sandbox: keep the server on your own machine
  (it listens on 127.0.0.1 only).
- **Facts are only as good as the search:** the Checker can miss mistakes, and a model can still cite a page
  wrongly. Treat the note as a draft to verify.
- **Quotas:** free tiers have per-minute and per-day limits. The app waits and retries; if the provider asks to
  wait more than 90 seconds, the run stops with a message.
- **Never publish `.env`.** It is listed in `.gitignore`, together with `runs/` and `.venv/`.
