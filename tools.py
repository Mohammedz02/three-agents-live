"""The external tools the agents can call. One Toolbox is created per run."""
import ast
import html
import os
import re
import subprocess
import sys
import tempfile

import httpx
from ddgs import DDGS

ALLOWED_IMPORTS = {"math", "statistics", "datetime", "decimal", "fractions", "json", "re", "itertools", "collections"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "__import__", "__builtins__", "__loader__", "__spec__"}


def describe(name, description, **fields):
    """Build the JSON schema that tells the model how to call a tool."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "required": list(fields),
        "properties": {k: {"type": "string", "description": v} for k, v in fields.items()}}}}


WEB_SEARCH = describe("web_search", "Search the web. Returns titles, links and short extracts.",
                      query="Short search query")
READ_PAGE = describe("read_page", "Open a page returned by web_search and extract the passages about some words.",
                     url="Exact link from a search result", look_for="Words to look for, separated by spaces")
RUN_PYTHON = describe("run_python", "Run a short Python calculation. Only print() output is returned. "
                      "No files, no network. Allowed imports: " + ", ".join(sorted(ALLOWED_IMPORTS)) + ".",
                      code="Python code that prints its results")


def check_code(code):
    """Refuse anything that is not plain calculation. Returns a reason, or None if acceptable."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        return f"syntax error: {error}"
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or "."]
        for module in modules:
            if module not in ALLOWED_IMPORTS:
                return f"import of '{module}' is not allowed"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"'{node.id}' is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"attribute '{node.attr}' is not allowed"
    return None


class Toolbox:
    def __init__(self):
        self.links = set()  # only pages found by a search can be opened

    def call(self, name, args):
        """Run a tool. Failures come back as text, so the agent can react to them."""
        try:
            return {"web_search": self.web_search, "read_page": self.read_page,
                    "run_python": self.run_python}[name](**args)
        except KeyError:
            return f"ERROR: unknown tool '{name}'."
        except Exception as error:
            return f"ERROR: {type(error).__name__}: {str(error)[:300]}"

    def web_search(self, query):
        results = DDGS(timeout=15).text(query, max_results=5)
        self.links.update(r["href"] for r in results)
        return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body'][:350]}" for r in results) or "No results."

    def read_page(self, url, look_for):
        if url not in self.links:
            return "ERROR: only links returned by web_search can be opened."
        page = httpx.get(url, timeout=15, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        page.raise_for_status()
        if "text" not in page.headers.get("content-type", ""):
            return "ERROR: this link is not a text page."
        text = re.sub(r"(?is)<(script|style|noscript|svg).*?</\1>|<[^>]+>", " ", page.text)
        text = re.sub(r"\s+", " ", html.unescape(text)).strip()
        words = [w.lower() for w in look_for.split() if len(w) > 1]
        size = 600
        blocks = [text[i:i + size] for i in range(0, len(text), size)]
        ranked = sorted(range(len(blocks)), key=lambda i: -sum(w in blocks[i].lower() for w in words))
        return "\n[…]\n".join(blocks[i] for i in sorted(ranked[:5])) or "The page has no readable text."

    def run_python(self, code):
        reason = check_code(code)
        if reason:
            return f"REFUSED: {reason}."
        env = {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}  # the API key is not passed on
        env["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory() as folder:
            try:
                done = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code], cwd=folder, env=env,
                                      capture_output=True, encoding="utf-8", errors="replace", timeout=8)
            except subprocess.TimeoutExpired:
                return "ERROR: stopped after 8 seconds."
        if done.returncode:
            return "ERROR: " + done.stderr.strip()[-500:]
        return done.stdout.strip()[:3000] or "No output: use print()."
