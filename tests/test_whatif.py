import pandas as pd

from modules.module1_classifier import classify_bom
from modules.module5_optimizer import build_cost_risk_candidates
from modules.whatif import run_scenario

BOM = pd.DataFrame([
    {"part_no": "RES-0402-10K", "quantity_required": 5000},
    {"part_no": "IGBT-G4PC50W", "quantity_required": 200},
    {"part_no": "MAG-WIRE-1.0MM", "quantity_required": 50},
])


def _setup():
    c, _, _ = classify_bom(BOM)
    return c, build_cost_risk_candidates(c)


def test_commodity_shock_raises_cost():
    classified, cands = _setup()
    r = run_scenario(classified, "commodity_shock", cands=cands,
                     commodity="copper", pct=0.30)
    assert r["delta"]["cost_after"] >= r["delta"]["cost_before"]


def test_demand_surge_raises_cost():
    classified, cands = _setup()
    r = run_scenario(classified, "demand_surge", cands=cands,
                     part_no="IGBT-G4PC50W", factor=2.0)
    assert r["delta"]["cost_delta"] > 0


def test_suspend_supplier_returns_delta_shape():
    classified, cands = _setup()
    sid = cands["IGBT-G4PC50W"]["options"][0]["supplier_id"]
    r = run_scenario(classified, "suspend_supplier", cands=cands, supplier_id=sid)
    assert set(r["delta"]) >= {"cost_delta", "risk_delta", "changed_suppliers"}


def test_unknown_scenario_raises():
    classified, cands = _setup()
    try:
        run_scenario(classified, "teleport", cands=cands)
        assert False
    except ValueError:
        pass
