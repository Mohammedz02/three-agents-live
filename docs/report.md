---
title: "Autonomous Multi-Agent Systems: Planning, Tools and Collaboration"
subtitle: "Synthesis report · Master TALN · Theme 9 · Group 9"
author: "RAHMANI Chouaib · MOUATS Amine · CHOUIMET Zaid · HARCHOUCHE Amine"
date: "15 December 2026"
lang: en
geometry: "a4paper,margin=2.3cm"
fontsize: 11pt
mainfont: "Liberation Serif"
sansfont: "Liberation Sans"
monofont: "Liberation Mono"
linkcolor: blue
urlcolor: blue
numbersections: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

# Introduction

A language model on its own turns text into text. An *agent* gives that model tools, memory and a plan,
so it can act on the world in a loop until a goal is reached. A *multi-agent system* splits the work between
several such agents with distinct roles. Our presentation followed this progression in four parts, guided by one
running question:

> *How many times more parameters does GPT-3 have than BERT-Large, and how many GB do its weights take at 16 bits?*

Parts 1 to 3 build the state of the art: what an agent is, how it plans, corrects itself and remembers, and how
frameworks organise several agents. Part 4 presents the system we built, a team of three agents in LangGraph, and
runs it live. This report summarises the presentation (Section 3), describes the architecture (Section 4) and the
demonstration (Section 5), and then analyses critically what worked and what did not (Section 6).

# Work division

The group followed the four-part split required by the brief. Each member prepared and presented one part.

| Part | Member | Topic | Slides |
|:--:|:----------------|:--------------------------------------------------|:-----:|
| 1 | RAHMANI Chouaib | What is an AI agent? Definition, tool calling, the ReAct pattern | 3–7 |
| 2 | MOUATS Amine | Planning (CoT, ToT, Plan-and-Solve), self-correction (Reflexion, Self-Refine), memory | 8–11 |
| 3 | CHOUIMET Zaid | Multi-agent frameworks: CrewAI, AutoGen, LangGraph | 12–17 |
| 4 | HARCHOUCHE Amine | Our team of three agents: design, implementation, live demo | 18–20 |

RAHMANI Chouaib also opened the talk (slides 1–2) and gave the conclusion (slide 21); questions (slide 22) were
taken by the whole group. The demonstration code, its README and the offline tests are published in the project
repository: <https://github.com/Mohammedz02/three-agents-live>. The slides are in `docs/presentation.pdf`.

# State of the art (Parts 1–3)

## What is an agent? (Part 1)

Following L. Weng (*LLM Powered Autonomous Agents*, 2023), we defined an agent as
**LLM + memory + tools + planning**. The LLM is the "brain" that decides what to do next; memory is the
information it keeps and can retrieve; tools are functions that act on the world; planning splits a goal into
steps. A chatbot maps *text in → text out*; an agent maps *goal in → actions in a loop → result*.

**Tool calling** works in four steps: (1) each tool is described to the model as a JSON Schema; (2) the model
replies with a JSON call such as `{"name": "web_search", "arguments": {"query": "BERT-Large parameters"}}`;
(3) *our code* validates the JSON and runs the tool; (4) the result is appended to the context. The key point is
that the model never runs the tool itself.

**ReAct** (Yao et al., ICLR 2023) interleaves *Thought → Action → Observation* until an answer is reached. On the
running question, the trace searches for both parameter counts (340 million, 175 billion), then computes the
ratio with Python instead of guessing it. The paper's HotpotQA results (PaLM-540B, prompting) show both the
strength and the limit of the pattern. Exact match is 25.7 % for Act only, 27.4 % for ReAct, 28.7 % for standard
prompting, 29.4 % for CoT, and 35.1 % for the best combination (ReAct → CoT-SC). In a hand-labelled sample of 50
trajectories per method, hallucination causes 56 % of CoT failures but 0 % of ReAct failures; however, 47 % of
ReAct failures are reasoning errors (including loops) and 23 % come from search results. Tools *ground* the
agent, but do not make it reason better.

## Planning, reflection and memory (Part 2)

Three ways to plan the reasoning were compared:

- **Chain-of-Thought** (Wei et al., NeurIPS 2022) writes the steps along one path: simple and one call, but an
  early error reaches the end.
- **Tree of Thoughts** (Yao et al., NeurIPS 2023) explores several branches, scores, prunes and backtracks: it
  recovers from a bad step at the cost of many more model calls (Game of 24, crosswords, writing).
- **Plan-and-Solve** (Wang et al., ACL 2023) writes a plan first, then follows it: fewer missing steps for one
  longer prompt.

A caveat applies to all three: written reasoning is not always the reasoning the model used (Turpin et al.,
NeurIPS 2023).

For **self-correction**, *Reflexion* (Shinn et al., NeurIPS 2023) acts, evaluates, writes a reflection in words
and retries with that note in memory. On the running question, a wrong attempt 175B ÷ 110M ≈ 1,591× produces the
note "110M is BERT-Base: check the variant first". *Self-Refine* (Madaan et al., NeurIPS 2023) loops
generate → feedback → refine with the same model on the same task. Two limits were stressed: on HotpotQA,
Reflexion's evaluator checks against the ground-truth answer, which is not available in deployment; and without
external feedback, self-correction can lower reasoning accuracy (Huang et al., ICLR 2024), partly because a model
tends to approve its own output (self-bias, Xu et al., ACL 2024).

**Memory** followed the CoALA taxonomy (Sumers et al., TMLR 2024): one *working memory* (the context window,
"short-term" in the brief) and three long-term stores: *episodic* (past experiences, e.g. "I confused Base and
Large"), *semantic* (facts, e.g. "BERT-Large: 340M") and *procedural* (skills: code, prompts, the agent's own
instructions). A vector store is a way of *retrieving* long-term memory (embeddings and top-k search), not a
memory type of its own.

## Multi-agent frameworks (Part 3)

A team buys focus: one role and its own tools per agent, less noise in each context, independent tasks in
parallel. It pays with more model calls, more waiting, and errors that travel between agents. The MAST study
(Cemri et al., NeurIPS 2025 Datasets & Benchmarks) identifies 14 failure modes in 3 categories across 7
frameworks and finds that gains over single agents are often minimal: a team must earn its place.

Three frameworks were compared on one question, *who decides what runs next?*

- **CrewAI** models a company: each agent has a role, a goal, a backstory, tools and optionally the right to
  delegate. Tasks run in a fixed order (`Process.sequential`, the default) or under a manager agent that plans,
  delegates and validates (`Process.hierarchical`).
- **AutoGen** models a conversation: agents post to a shared message thread and a selector chooses the next
  speaker (round-robin, an LLM selector, a custom function, or handoff messages). The slides note that the
  repository has been archived in favour of the Microsoft Agent Framework.
- **LangGraph** models a state graph written by the developer: nodes are functions, edges and *conditional* edges
  decide what runs next, a typed state object is shared, and a checkpointer can save a snapshot at each step to
  resume after a failure.

CrewAI fits role-based pipelines, AutoGen open dialogue, and LangGraph loops that need strict, bounded control.
That last property is what our demonstration needed, so we chose LangGraph.

# Architecture of our system (Part 4)

## The team

The system answers any question with three agents that share one LangGraph state:

1. **Researcher**, with `web_search` (DuckDuckGo, no API key) and `read_page`, lists facts, each followed by its
   link. It must not conclude or invent a link.
2. **Writer**, with no tools, writes a note of at most 250 words using only those facts, keeps each link and shows
   the calculation behind any derived figure.
3. **Checker**, with `run_python`, `web_search` and `read_page`, recalculates every derived figure, verifies the
   main claims, and ends by calling `submit_verdict(approved, feedback)`.

```
START → researcher → writer → checker ─┬─ approved, or 2 corrections done → END
                       ▲               │
                       └── rejected ───┘
```

The shared state is a `TypedDict` with six fields: `question`, `facts`, `draft`, `feedback`, `approved` and
`revisions`. After each Checker verdict, `route()` returns `END` if the note is approved or if
`revisions >= MAX_REVISIONS` (2); otherwise the graph goes back to the Writer with the feedback. A note that is
still rejected after two corrections is shown as "not verified".

## Design rules

- **Every verdict follows a tool call.** If the Checker calls `submit_verdict` before using any tool, the call is
  refused with "verify at least one claim with a tool first". An unclear verdict counts as a rejection.
- **Bounded loops.** Each agent runs its own ReAct loop for at most 7 model turns; the graph allows at most 2
  corrections.
- **Restricted Python.** The Checker's code is parsed first: only calculation modules (`math`, `statistics`,
  `datetime`, `decimal`, `fractions`, `json`, `re`, `itertools`, `collections`) may be imported, and names such as
  `open`, `exec`, `eval`, `getattr` and private attributes are refused. Accepted code runs in a separate process,
  in an empty temporary folder, with an 8-second limit and without the API key. This is a filter, not a full
  sandbox, so the server listens on 127.0.0.1 only.
- **Only searched pages can be opened.** `read_page` accepts only links returned by `web_search`.
- **Planted error (test mode).** When enabled, a second prompt rewrites the first draft with exactly one wrong
  figure or conclusion, and the page says so, to show whether the Checker catches it.

## Implementation

| File | Role |
|:----------------------|:------------------------------------------------------|
| `agents.py` | Prompts, the ReAct loop, the LangGraph graph and `route()` |
| `tools.py` | Web search, page reader, restricted Python |
| `llm.py` | Provider choice (any OpenAI-compatible API; Gemini by default), retries, rate limits, key switching |
| `app.py` | FastAPI server: streams events as JSON lines, saves and lists recordings |
| `index.html` | The interface |
| `tests/test_offline.py` | Checks that need no key and no internet |

The model is `gemini-2.5-flash` through Gemini's OpenAI-compatible endpoint. Each agent emits events as it works
(`prompt`, `thought`, `tool`, `result`, `message`, `verdict`), and LangGraph emits the full state after each
node. The server streams them to the page as they happen and saves the finished run in `runs/` so that it can be
replayed without internet.

**Visualisation.** The brief asks for real-time display of the exchanges between agents, of tool use and of the
final report. The page (Figure 1) keeps the three-agent diagram pinned at the top. In step-by-step mode, each
press of *Next* shows one event: the active agent is highlighted, a dot travels along the arrow at each
hand-over, the "sent back" loop flashes on a rejection, and one sentence explains the step and names the code
that runs it. The step's box (prompt, tool call, result, verdict…) opens and earlier ones close; each box is
tinted with its agent's colour. A side panel shows the shared state: fields read by the active agent are
outlined, and fields written in this step are tinted with their old → new values.

![Step-by-step view: the Researcher's web search at step 23 of a 50-step recorded run.](img/step-view.png){width=78%}

**Reproducibility.** The README lists the install commands for Linux, macOS and Windows, `requirements.txt` pins
version ranges, and `python tests/test_offline.py` runs the whole graph with a scripted fake model (the Checker
rejects once, then approves), plus the key switching, the Python filter and the recording names, without a key
or internet.

# The demonstration

## The running question

With the figures used throughout the slides (BERT-Large: 340 million parameters; GPT-3: 175 billion), the
expected answer is 175 × 10^9^ ÷ 340 × 10^6^ ≈ **514.7×** more parameters, and at 16 bits (2 bytes per
parameter) 175 × 10^9^ × 2 bytes = **350 GB** of weights (about 326 GiB). The trap discussed in Part 2 is the
BERT variant: dividing by BERT-Base's 110 million gives ≈ 1,591×.

## Recorded runs

Four runs were recorded on 15 December 2026 and are replayable from the page. All four ended with an approved
note.

| Question | Planted | Steps | Tool calls | Verdicts | Fixes | Time |
|:--------------------------|:-------:|:-----:|:-------------------------|:---------------------|:-----:|:-----:|
| Days 1 Jan–14 Jul 2026 | yes | 36 | 4 search, 2 Python | reject, approve | 1 | 30 s |
| Llama 3.1 on 24 GB (run A) | no | 48 | 4 search, 2 Python | reject, reject, approve | 2 | 33 s |
| Llama 3.1 on 24 GB (run B) | no | 26 | 6 search | approve | 0 | 40 s |
| Sundays since 24 Jul 2026 | no | 50 | 6 search, 1 page, 2 Python | reject, approve | 1 | 47 s |

**Planted error caught.** In the first run, the saboteur prompt changed the fraction 195/365 to 38/73. The
Checker ran `print(195 / 5)` and `print(365 / 5)`, obtained 39.0 and 73.0, and rejected the note: it simplifies to
39/73. The Writer corrected it; the Checker recomputed the dates with `datetime` (194 days elapsed) and approved.

**Missing calculation forced.** For the Sundays question, the first note said the facts were not enough. The
Checker counted with `datetime` from the current date, rejected the note with the result (21 Sundays), and
approved the corrected note after a second count. We confirmed independently that 21 is correct.

**A real error rejected, then accepted.** In Llama run A, the Checker computed that Llama 3.1 8B at 16 bits
(16 GB) plus a 128K-token KV cache (16 GB) needs about 32 GB, more than the card's 24 GB, and rejected the
note's claim that the full context fits. After the Writer's correction, the Checker rejected again, this time
because the corrected note contradicted the Researcher's fact ("about 22.8 GB"); the third note restored that
fact and was approved. Run B, on the same question, was approved at once with the same claim.

# Critical analysis

**What worked.** The bounded loop did what it was designed for: every verdict followed a tool call, two of the
four runs show a correction triggered by a Python calculation, and the planted error was caught in one round.
Calculation questions (dates, fractions, counts) are where the Checker is strongest: its verdicts rest on code
output rather than on the model's opinion, which is the "outside signal" that Part 2 found missing in pure
self-correction.

**Errors travel between agents.** Llama run A is the clearest lesson. The Checker's own calculation was right,
but its prompt also tells it to verify claims "against the facts", and the facts came from the Researcher. When
the Writer applied the correction, the Checker sided with the Researcher's figure and ended up approving the claim
it had first disproved. Run B approved the same claim without any calculation. This is the failure mode MAST
describes: an error introduced early is passed on, and the downstream agent trusts its colleague. Facts carry
links, but nothing checks that a page really says what the fact claims; in run A some cited links were
placeholders on `example.com`, and no agent objected.

**Verification is only as good as its inputs.** The Checker verifies consistency and arithmetic well; it does not
verify sources. A stricter design would make it re-open each cited link with `read_page` before approving, treat
a contradiction between its own calculation and a fact as a reason to reject, and reject placeholder domains.

**Cost and limits of a team.** A run takes 30 to 50 seconds and 26 to 50 events, against a few seconds for a
single model call; most of the time goes to web searches and model turns. Free-tier quotas were a practical
limit during development: the default model first chosen (`gemini-3.8-flash`) returned HTTP 503 errors, so we
moved to `gemini-2.5-flash`, and `llm.py` can switch to another key when one reaches its quota (provider terms
on usage limits should be checked before relying on this). Answers also vary between runs, as runs A and B show,
so a single demo run proves the mechanism, not the reliability.

**Engineering limits.** The Python filter is not a sandbox, so the app must stay on a local machine. The graph
uses no checkpointer, so a crash loses the run (the saved recording only covers finished runs). The interface
mirrors which state fields each agent reads by hand, so it must be updated if `agents.py` changes.

# Conclusion

The presentation went from one agent that reasons and acts, to an agent that plans, corrects itself and
remembers, to teams organised by a framework, and ended with a working team of three. Three conclusions came
out of it. Tools ground an agent but do not make it reason better: ReAct removes hallucination as a failure cause
on HotpotQA, yet reasoning errors remain. Self-correction needs an outside signal: Reflexion's evaluator relies
on the true answer, and without feedback accuracy can drop. An independent checker with tools, in a bounded loop,
makes the output verifiable: every verdict follows a tool call, or the note says "not verified".

Our demonstration supports the third point for calculations and shows its limit for facts: a checker that trusts
the researcher's facts can be pulled back to an error it had found. The natural next steps are source
verification by the Checker, a checkpointer for recovery, and repeated runs to measure how often the team's
answer is right, rather than relying on single demonstrations.

# References

- Cemri, M. et al. *Why Do Multi-Agent LLM Systems Fail?* NeurIPS 2025, Datasets & Benchmarks (MAST).
- Huang, J. et al. *Large Language Models Cannot Self-Correct Reasoning Yet.* ICLR 2024.
- Madaan, A. et al. *Self-Refine: Iterative Refinement with Self-Feedback.* NeurIPS 2023.
- Shinn, N. et al. *Reflexion: Language Agents with Verbal Reinforcement Learning.* NeurIPS 2023.
- Sumers, T. et al. *Cognitive Architectures for Language Agents (CoALA).* TMLR 2024.
- Turpin, M. et al. *Language Models Don't Always Say What They Think.* NeurIPS 2023.
- Wang, L. et al. *Plan-and-Solve Prompting.* ACL 2023.
- Wei, J. et al. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022.
- Weng, L. *LLM Powered Autonomous Agents.* Lil'Log, 2023.
- Xu, W. et al. *Pride and Prejudice: LLM Amplifies Self-Bias in Self-Refinement.* ACL 2024.
- Yao, S. et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
- Yao, S. et al. *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* NeurIPS 2023.
- Framework documentation as cited on the slides (checked 15 December 2026): docs.crewai.com,
  microsoft.github.io/autogen, learn.microsoft.com/agent-framework, docs.langchain.com/oss/python/langgraph.
