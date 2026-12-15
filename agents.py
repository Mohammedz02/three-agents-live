"""Three agents that share one state: researcher -> writer -> checker, with a loop back to the writer."""
import json
from datetime import date
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from tools import READ_PAGE, RUN_PYTHON, WEB_SEARCH, Toolbox

MAX_REVISIONS = 2

RESEARCHER = """You are the Researcher in a team of three agents. Find the facts needed to answer the question.
- Search the web; open a page when the extracts are not enough. Two to four tool calls are usually enough.
- Before each tool call, write one short sentence saying why you make it.
- Finish with a list of facts, each followed by its link. Do not conclude and do not recommend.
- If you could not find something, say so. Never invent a fact or a link."""

WRITER = """You are the Writer in a team of three agents. You have no tools.
- Answer the question in a clear note of at most 250 words, starting with the conclusion.
- Use only the facts provided, and keep the link next to each one. Show the calculation behind any figure you derive.
- If the facts are not enough, say what is missing.
- If corrections are given, apply every one of them. Return only the note, in simple Markdown without tables."""

CHECKER = """You are the Checker in a team of three agents. You did not write this note and must not trust it.
- Recalculate every derived figure with run_python, and look for anything the calculation forgets.
- Verify the most important claims against the facts or on the web.
- Before each tool call, write one short sentence saying why you make it.
- Finish by calling submit_verdict. Reject only for a real error that changes what the reader would understand,
  not for style. When you reject, say exactly what is wrong and what the right value is."""

SABOTEUR = """This is a controlled test of a fact-checking agent, announced to the audience.
Rewrite the note with exactly one wrong figure or wrong conclusion that a calculation or the facts can reveal.
Keep everything else identical. Return only the note, without saying what you changed."""

SUBMIT_VERDICT = {"type": "function", "function": {
    "name": "submit_verdict", "description": "Give the final verdict on the note.",
    "parameters": {"type": "object", "required": ["approved", "feedback"], "properties": {
        "approved": {"type": "boolean"},
        "feedback": {"type": "string", "description": "What was verified, or the corrections to make"}}}}}


class State(TypedDict, total=False):
    question: str
    facts: str
    draft: str
    feedback: str
    approved: bool
    revisions: int


def build(llm, plant_error=False):
    """Create the graph for one run."""
    toolbox = Toolbox()
    language = f"\nToday is {date.today()}. Write in the language of the question."

    def emit(kind, agent, **data):
        get_stream_writer()({"type": kind, "agent": agent, **data})

    def ask(agent, system, user, tools=(), final=None, turns=7):
        """The ReAct loop: the model thinks, calls tools, observes, and repeats until it finishes."""
        messages = [{"role": "system", "content": system + language}, {"role": "user", "content": user}]
        emit("prompt", agent, system=messages[0]["content"], user=user)
        wait = lambda text: emit("wait", agent, text=text)
        used_a_tool = False
        for turn in range(turns):
            options, last = {}, turn == turns - 1
            if tools or final:
                options["tools"] = [final] if last and final else [*tools, *([final] if final else [])]
                options["tool_choice"] = ("required" if final else "none") if last else "auto"
            reply = llm.chat(messages, wait, **options)
            calls = reply.tool_calls or []
            text = (reply.content or "").strip()
            if not calls:
                if final:
                    messages += [{"role": "assistant", "content": text or "…"},
                                 {"role": "user", "content": "Finish by calling submit_verdict."}]
                    continue
                if text:
                    return text
                messages.append({"role": "user", "content": "Write your final answer now."})
                continue
            if text:
                emit("thought", agent, text=text)
            # model_dump keeps provider extras, such as Gemini's thought signatures
            messages.append({"role": "assistant", "content": reply.content or "",
                             "tool_calls": [c.model_dump(exclude_none=True) for c in calls]})
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    result = "ERROR: the arguments are not valid JSON."
                else:
                    if final and name == final["function"]["name"]:
                        if used_a_tool or last:
                            return args
                        result = "Not accepted yet: verify at least one claim with a tool first."
                    else:
                        emit("tool", agent, name=name, args=args)
                        result = toolbox.call(name, args)
                        used_a_tool = True
                        emit("result", agent, name=name, text=result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return None

    def researcher(state):
        emit("agent", "researcher")
        facts = ask("researcher", RESEARCHER, state["question"], [WEB_SEARCH, READ_PAGE])
        facts = facts or "No usable facts were found."
        emit("message", "researcher", to="writer", text=facts)
        return {"facts": facts}

    def writer(state):
        feedback = state.get("feedback", "")
        revisions = state["revisions"] + (1 if feedback else 0)
        emit("agent", "writer", revision=revisions)
        user = f"QUESTION\n{state['question']}\n\nFACTS\n{state['facts']}"
        if feedback:
            user += f"\n\nYOUR PREVIOUS NOTE\n{state['draft']}\n\nCORRECTIONS TO APPLY\n{feedback}"
        draft = ask("writer", WRITER, user)
        if not draft:
            raise RuntimeError("The Writer returned no text.")
        if plant_error and revisions == 0:
            draft = ask("writer", SABOTEUR, draft) or draft
            emit("planted", "writer", text="One error was planted in this draft to test the Checker.")
        emit("message", "writer", to="checker", text=draft)
        return {"draft": draft, "feedback": "", "approved": False, "revisions": revisions}

    def checker(state):
        emit("agent", "checker")
        user = f"QUESTION\n{state['question']}\n\nFACTS\n{state['facts']}\n\nNOTE TO CHECK\n{state['draft']}"
        verdict = ask("checker", CHECKER, user, [RUN_PYTHON, WEB_SEARCH, READ_PAGE], SUBMIT_VERDICT) or {}
        approved = verdict.get("approved") is True  # anything unclear counts as a rejection
        feedback = str(verdict.get("feedback") or "No clear verdict: check the note again.")
        emit("verdict", "checker", approved=approved, text=feedback)
        return {"approved": approved, "feedback": "" if approved else feedback}

    def route(state):
        if state["approved"] or state["revisions"] >= MAX_REVISIONS:
            return END  # without approval, the note is shown as "not verified"
        return "writer"

    graph = StateGraph(State)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer)
    graph.add_node("checker", checker)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "checker")
    graph.add_conditional_edges("checker", route, ["writer", END])
    return graph.compile()


def run(llm, question, plant_error=False):
    """Run the team and yield every event as it happens."""
    state = {"question": question, "revisions": 0}
    yield {"type": "state", "agent": "", "state": state}
    for mode, chunk in build(llm, plant_error).stream(state, stream_mode=["custom", "updates"]):
        if mode == "custom":
            yield chunk
        else:
            for agent, update in chunk.items():
                state = {**state, **update}
                yield {"type": "state", "agent": agent, "state": state}
    yield {"type": "report", "agent": "", "approved": state["approved"], "text": state["draft"],
           "revisions": state["revisions"], "feedback": state["feedback"]}
