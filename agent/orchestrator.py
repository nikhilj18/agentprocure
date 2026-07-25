# agent/orchestrator.py
# ─────────────────────────────────────────────────────────────
# Stage 2.5 — the Claude-driven agent orchestrator (the headline
# feature that makes "AgentProcure" literal).
#
# Given a BOM and an optional natural-language goal, Claude decides
# which of the five analytics tools (agent/tools.py) to call, calls
# them via the Messages API tool-use loop, reads their structured
# results, and returns a buyer-ready recommendation that cites the
# specific numbers behind each decision. A grounding post-check flags
# any $ / % figure in the narrative that isn't present in a tool result.
#
# Requires ANTHROPIC_API_KEY to run live. The loop is unit-tested with
# a mock client (tests/test_orchestrator.py), so CI needs no API key.
# ─────────────────────────────────────────────────────────────

import json
import os
import re

from agent.tools import TOOL_SPECS, run_tool

DEFAULT_MODEL = os.getenv("AGENT_MODEL", "claude-opus-4-8")
MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "8"))

SYSTEM_PROMPT = (
    "You are a procurement analyst for AgentProcure. Given a Bill of Materials "
    "and an optional buyer goal, decide which tools to call, call them, and "
    "produce a concise, buyer-ready sourcing recommendation.\n\n"
    "Rules:\n"
    "- Use the tools to get every number. NEVER invent figures (costs, risk "
    "scores, TOPSIS scores, forecasts, savings) that a tool did not return.\n"
    "- Cite the specific numbers that justify each choice (e.g. risk score, "
    "landed cost, TOPSIS score, forecast).\n"
    "- Classify the BOM first when a goal depends on part class; rank suppliers "
    "and score risk for the parts that matter; use optimize_sourcing for the "
    "overall plan and forecast_cost for commodity exposure.\n"
    "- Be explicit about trade-offs (cost vs risk) and end with a clear "
    "recommendation."
)

# $1,234.56 / $18.88 / 62% / 8.17% / plain integers like a risk score of 65
_FIGURE_RE = re.compile(r"\$\s?[\d,]+(?:\.\d+)?|\b\d+(?:\.\d+)?\s?%")


def _normalize_number(tok):
    return tok.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")


def _grounding_check(answer, tool_outputs_json):
    """Flag $ / % figures in the answer not present in any tool output.
    Heuristic (substring match on the normalized numeric value)."""
    haystack = _normalize_number(tool_outputs_json)
    ungrounded = []
    for m in _FIGURE_RE.findall(answer):
        val = _normalize_number(m)
        if val and val not in haystack:
            ungrounded.append(m.strip())
    return sorted(set(ungrounded))


def _build_prompt(bom, goal):
    lines = [f"- {r.get('part_no')} x{r.get('quantity_required')}" for r in bom]
    prompt = "BOM:\n" + "\n".join(lines)
    prompt += "\n\nGoal: " + (goal.strip() if goal else
                              "Recommend a balanced sourcing plan.")
    return prompt


def ask_agentprocure(goal, bom, client=None, model=DEFAULT_MODEL,
                     max_turns=MAX_TURNS):
    """Run the tool-grounded agent loop.

    `bom` is a list of {part_no, quantity_required} dicts. `client` may be
    injected (for tests); otherwise an anthropic.Anthropic() is created
    (reads ANTHROPIC_API_KEY). Returns a dict with the final answer, the
    tool calls made, turn count, and the grounding check.
    """
    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    messages = [{"role": "user", "content": _build_prompt(bom, goal)}]
    tool_calls = []
    answer = ""
    turns = 0
    hit_guard = False

    for turns in range(1, max_turns + 1):
        resp = client.messages.create(
            model=model, max_tokens=4096,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT, tools=TOOL_SPECS, messages=messages,
        )
        if resp.stop_reason != "tool_use":
            answer = "".join(b.text for b in resp.content if b.type == "text")
            break
        # Echo the full assistant content back (thinking blocks included).
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            try:
                out = run_tool(block.name, dict(block.input))
                is_error = False
            except Exception as e:
                out = {"error": str(e)}
                is_error = True
            tool_calls.append({"name": block.name, "args": dict(block.input),
                               "result": out})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out), "is_error": is_error})
        messages.append({"role": "user", "content": results})
    else:
        hit_guard = True

    tool_json = json.dumps([c["result"] for c in tool_calls])
    return {
        "answer": answer,
        "tool_calls": tool_calls,
        "turns": turns,
        "hit_turn_guard": hit_guard,
        "model": model,
        "ungrounded_figures": _grounding_check(answer, tool_json),
    }
