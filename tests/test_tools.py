import json

import pytest

from agent.tools import (
    run_tool, TOOL_SPECS, classify_bom, forecast_cost, reset_caches,
)

BOM = [{"part_no": "IGBT-G4PC50W", "quantity_required": 200},
       {"part_no": "RES-0402-10K", "quantity_required": 5000}]


def test_all_tools_have_specs():
    names = {t["name"] for t in TOOL_SPECS}
    assert names == {"classify_bom", "rank_suppliers", "forecast_cost",
                     "score_risk", "optimize_sourcing"}
    for t in TOOL_SPECS:
        assert t["input_schema"]["type"] == "object"


def test_classify_bom_typed_result():
    res = classify_bom(BOM)
    assert 0.0 <= res.cv_accuracy <= 1.0
    assert len(res.items) == 2
    assert {i.component_class for i in res.items} <= {
        "Commodity", "Critical", "Custom", "Unknown"}


def test_forecast_cost_interval_valid():
    fc = forecast_cost("copper", 3)
    assert len(fc.point) == len(fc.lower_95) == len(fc.upper_95) == 3
    for lo, pt, hi in zip(fc.lower_95, fc.point, fc.upper_95):
        assert lo <= pt <= hi


def test_forecast_cost_unknown_commodity_raises():
    with pytest.raises(ValueError):
        forecast_cost("unobtanium", 3)


def test_run_tool_roundtrips_json():
    for name, args in [
        ("classify_bom", {"bom": BOM}),
        ("rank_suppliers", {"part_no": "IGBT-G4PC50W"}),
        ("forecast_cost", {"commodity": "aluminum", "horizon": 2}),
        ("score_risk", {"part_no": "IGBT-G4PC50W"}),
        ("optimize_sourcing", {"bom": BOM, "objective": "balanced"}),
    ]:
        out = run_tool(name, args)
        assert json.loads(json.dumps(out)) == out    # JSON-serializable


def test_run_tool_unknown_raises():
    with pytest.raises(KeyError):
        run_tool("nonexistent_tool", {})


def test_reset_caches_is_callable():
    reset_caches()   # should not raise
