from types import SimpleNamespace

import agent.orchestrator as orch
from agent.orchestrator import ask_agentprocure, _grounding_check

BOM = [{"part_no": "IGBT-G4PC50W", "quantity_required": 200}]


def _tool_use(name, inp, id="toolu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=inp, id=id)


def _text(t):
    return SimpleNamespace(type="text", text=t)


class _Resp:
    def __init__(self, stop_reason, content):
        self.stop_reason = stop_reason
        self.content = content


class _MockClient:
    """Returns scripted responses in order from client.messages.create()."""
    def __init__(self, script):
        self._script = list(script)
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        return self._script.pop(0)


def test_grounding_check_flags_fabricated_figures():
    tool_json = '[{"total_value": 15912.0, "avg_risk": 47.0}]'
    answer = "Plan totals $15,912 at 47.0 risk, saving $99,999 (fabricated)."
    ung = _grounding_check(answer, tool_json)
    assert "$99,999" in ung
    assert "$15,912" not in ung          # present in tool output → grounded


def test_agent_loop_calls_tool_then_answers(monkeypatch):
    # Deterministic tool result so we can craft grounded/ungrounded citations.
    monkeypatch.setattr(orch, "run_tool",
                        lambda name, args: {"total_value": 15912.0, "avg_risk": 47.0})
    script = [
        _Resp("tool_use", [_tool_use("optimize_sourcing",
                                     {"bom": BOM, "objective": "balanced"})]),
        _Resp("end_turn", [_text("Recommended plan totals $15,912 at 47.0 risk. "
                                 "This beats the $88,888 worst case.")]),
    ]
    out = ask_agentprocure("lowest risk", BOM, client=_MockClient(script))
    assert out["turns"] == 2
    assert len(out["tool_calls"]) == 1
    assert out["tool_calls"][0]["name"] == "optimize_sourcing"
    assert not out["hit_turn_guard"]
    # $88,888 is not in the tool output → flagged; $15,912 is grounded.
    assert out["ungrounded_figures"] == ["$88,888"]


def test_agent_loop_respects_turn_guard(monkeypatch):
    monkeypatch.setattr(orch, "run_tool", lambda name, args: {"ok": True})
    # Always asks for a tool → never terminates on its own.
    always_tool = [_Resp("tool_use", [_tool_use("classify_bom", {"bom": BOM})])
                   for _ in range(20)]
    out = ask_agentprocure("x", BOM, client=_MockClient(always_tool), max_turns=3)
    assert out["hit_turn_guard"] is True
    assert out["turns"] == 3
    assert len(out["tool_calls"]) == 3
