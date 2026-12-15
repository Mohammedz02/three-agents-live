"""Offline checks: no API key and no internet needed.  Run with:  python tests/test_offline.py"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import httpx
from openai import RateLimitError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update(PROVIDER="gemini", API_KEY="key-one,key-two,key-three", MODEL="test-model")  # .env never overrides these

import agents  # noqa: E402
import app  # noqa: E402
import llm  # noqa: E402
from tools import Toolbox, check_code  # noqa: E402


def test_python_filter():
    assert check_code("import math\nprint(math.sqrt(16))") is None
    assert "not allowed" in check_code("import os")
    assert "not allowed" in check_code("open('x')")
    assert "not allowed" in check_code("().__class__")
    box = Toolbox()
    assert box.run_python("print(6 * 7)") == "42"
    assert box.run_python("import subprocess").startswith("REFUSED")
    assert box.run_python("print(__import__('os'))").startswith("REFUSED")
    assert box.read_page("https://example.com", "x").startswith("ERROR")  # only links from a search


def rate_limit():
    response = httpx.Response(429, request=httpx.Request("POST", "http://test"), headers={"retry-after": "1"})
    return RateLimitError("quota", response=response, body=None)


class FakeClient:
    """Stands in for one OpenAI client, i.e. one API key."""

    def __init__(self, name, exhausted):
        self.name, self.exhausted, self.calls = name, exhausted, 0
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, **_):
        self.calls += 1
        if self.exhausted:
            raise rate_limit()
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=self.name)])


def test_key_switching():
    llm.time.sleep = lambda _: None  # no real waiting in tests
    model, log = llm.LLM(), []
    assert len(model.clients) == 3
    model.clients = [FakeClient("k1", True), FakeClient("k2", True), FakeClient("k3", False)]
    llm.LLM.key = 0
    assert model.chat([], log.append) == "k3" and llm.LLM.key == 2
    assert log == ["Quota reached on key 1, switching to key 2", "Quota reached on key 2, switching to key 3"]
    assert model.chat([], log.append) == "k3" and model.clients[0].calls == 1  # stays on the working key
    model.clients = [FakeClient("a", True), FakeClient("b", True)]
    llm.LLM.key = 0
    try:
        model.chat([], log.append)
        raise AssertionError("expected the quota error")
    except RuntimeError as error:
        assert "quota" in str(error).lower()


def message(content="", calls=()):
    """A reply shaped like openai's ChatCompletionMessage."""
    tool_calls = [types.SimpleNamespace(
        id=f"call{i}", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)),
        model_dump=lambda exclude_none=True, n=name, a=args, i=i: {
            "id": f"call{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}})
        for i, (name, args) in enumerate(calls)]
    return types.SimpleNamespace(content=content, tool_calls=tool_calls or None)


class ScriptedLLM:
    """Plays the three agents without a model: the Checker rejects once, then approves."""

    def __init__(self):
        self.verdicts = [False, True]

    def chat(self, messages, on_wait, **options):
        system, last = messages[0]["content"], messages[-1]
        if system.startswith("You are the Researcher"):
            return message("- 2 + 2 = 4 (https://example.com/sum)")
        if system.startswith("You are the Writer"):
            return message("The answer is 4.")
        if last["role"] == "user":  # Checker, first turn: verify with Python
            return message("I recalculate.", [("run_python", {"code": "print(2 + 2)"})])
        approved = self.verdicts.pop(0)
        return message("", [("submit_verdict", {"approved": approved, "feedback": "ok" if approved else "Show the sum."})])


def test_graph_loop():
    events = list(agents.run(ScriptedLLM(), "What is 2 + 2?"))
    # researcher -> writer -> checker (rejects) -> writer -> checker (approves)
    assert [e["agent"] for e in events if e["type"] == "agent"] == ["researcher", "writer", "checker", "writer", "checker"]
    result = next(e for e in events if e["type"] == "result")
    assert result["name"] == "run_python" and result["text"] == "4"  # the Checker really ran Python
    report = events[-1]
    assert report["type"] == "report" and report["approved"] is True and report["revisions"] == 1


def test_recording_names():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "20260101-000000.json"
        path.write_text(json.dumps([{"type": "state", "state": {"question": "Is it   raining?"}},
                                    {"type": "planted"}]), encoding="utf-8")
        assert app.label(path) == "Is it raining? (planted error)"
        path.write_text("not json", encoding="utf-8")
        assert app.label(path) == "20260101-000000"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
    print("All offline checks passed.")
