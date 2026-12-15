"""Local web server. Start with:  python app.py   then open http://127.0.0.1:8000"""
import json
import re
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agents import run
from llm import LLM

HERE = Path(__file__).parent
RUNS = HERE / "runs"
app = FastAPI()


class Request(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    plant_error: bool = False


@app.get("/")
def page():
    return FileResponse(HERE / "index.html")


def label(path):
    """Name a recording after its question, so the list is readable."""
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
        name = " ".join(events[0]["state"]["question"].split())
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return path.stem
    name = name if len(name) <= 70 else name[:69] + "…"
    return name + (" (planted error)" if any(e.get("type") == "planted" for e in events) else "")


@app.get("/info")
def info():
    runs, seen = [], {}
    for f in sorted(RUNS.glob("*.json"))[-20:]:  # oldest first, so a repeated question is numbered in order
        name = label(f)
        seen[name] = seen.get(name, 0) + 1
        runs.insert(0, {"file": f.name, "name": name + (f" #{seen[name]}" if seen[name] > 1 else "")})
    try:
        llm = LLM()
        return {"model": f"{llm.model} ({llm.provider})", "error": "", "runs": runs}
    except RuntimeError as error:
        return {"model": "", "error": str(error), "runs": runs}


@app.get("/runs/{name}")
def recording(name: str):
    if not re.fullmatch(r"[0-9-]+\.json", name) or not (RUNS / name).is_file():
        raise HTTPException(404)
    return FileResponse(RUNS / name)


@app.post("/ask")
def ask(request: Request):
    def stream():
        start, events = time.time(), []
        try:
            for event in run(LLM(), request.question.strip(), request.plant_error):
                event["t"] = round(time.time() - start, 2)
                events.append(event)
                yield json.dumps(event, ensure_ascii=False) + "\n"
            # A finished run is saved, so it can be replayed if the network fails on the day
            RUNS.mkdir(exist_ok=True)
            (RUNS / time.strftime("%Y%m%d-%H%M%S.json")).write_text(
                json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as error:
            yield json.dumps({"type": "error", "agent": "", "text": f"{type(error).__name__}: {error}"[:600]}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
