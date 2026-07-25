import pandas as pd

from modules.module1_classifier import classify_bom
from modules.module5_optimizer import (
    build_cost_risk_candidates, optimize_milp, pareto_frontier,
)

BOM = pd.DataFrame([
    {"part_no": "RES-0402-10K", "quantity_required": 5000},
    {"part_no": "IGBT-G4PC50W", "quantity_required": 200},
    {"part_no": "ASM-XFMR-LVCT", "quantity_required": 100},
])


def _classified():
    c, _, _ = classify_bom(BOM)
    return c


def test_milp_assigns_exactly_one_supplier_per_part():
    cands = build_cost_risk_candidates(_classified())
    sol = optimize_milp(cands, cost_weight=0.5)
    assert sol["status"] == "Optimal"
    # one supplier per part with candidates
    assert set(sol["assignment"]) == set(cands)
    for p, choice in sol["assignment"].items():
        assert choice["supplier_id"] in {o["supplier_id"]
                                         for o in cands[p]["options"]}


def test_min_cost_weight_is_not_more_expensive_than_min_risk():
    cands = build_cost_risk_candidates(_classified())
    all_cost = optimize_milp(cands, cost_weight=1.0)   # pure cost
    all_risk = optimize_milp(cands, cost_weight=0.0)   # pure risk
    assert all_cost["total_cost"] <= all_risk["total_cost"] + 1e-6


def test_dominant_option_is_chosen():
    # Hand-built: part P1 has a strictly dominant supplier (cheaper AND safer).
    cands = {"P1": {"qty": 1, "class": "Commodity", "options": [
        {"supplier_id": 1, "supplier_name": "Good", "country": "USA",
         "cost": 10.0, "risk": 10},
        {"supplier_id": 2, "supplier_name": "Bad", "country": "China",
         "cost": 20.0, "risk": 80}]}}
    for w in (0.0, 0.5, 1.0):
        sol = optimize_milp(cands, cost_weight=w)
        assert sol["assignment"]["P1"]["supplier_id"] == 1


def test_pareto_frontier_points_are_non_dominated_and_distinct():
    front = pareto_frontier(_classified(), concentration_cap=0.5)
    assert len(front) >= 1
    seen = {(p["total_cost"], p["avg_risk"]) for p in front}
    assert len(seen) == len(front)                    # distinct
    # non-dominated: sorted by cost => risk must be strictly decreasing
    ordered = sorted(front, key=lambda d: d["total_cost"])
    risks = [p["avg_risk"] for p in ordered]
    assert all(a > b for a, b in zip(risks, risks[1:])) or len(risks) == 1
