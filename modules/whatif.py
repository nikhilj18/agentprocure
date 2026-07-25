# modules/whatif.py
# ─────────────────────────────────────────────────────────────
# Stage 2.6 — what-if / scenario simulation.
#
# Each scenario perturbs the MILP candidate matrix (Stage 2.4) and
# re-optimizes, returning before/after deltas (cost, risk, and which
# suppliers changed). Perturbing the pre-built matrix keeps each
# scenario cheap. Used by the dashboard and the agent orchestrator.
# ─────────────────────────────────────────────────────────────

import copy

from modules.module3_cost import COMPONENT_PRICE_MAP
from modules.module5_optimizer import build_cost_risk_candidates, optimize_milp

_CAP = 0.5
_WEIGHT = 0.5


def _solve(cands):
    return optimize_milp(cands, cost_weight=_WEIGHT, concentration_cap=_CAP)


def _plan_summary(sol):
    return {
        "total_cost": sol["total_cost"],
        "avg_risk": sol["avg_risk"],
        "suppliers": {p: o["supplier_name"] for p, o in sol["assignment"].items()},
    }


def _delta(base, scen):
    changed = [
        {"part_no": p, "from": base["suppliers"].get(p),
         "to": scen["suppliers"].get(p)}
        for p in set(base["suppliers"]) | set(scen["suppliers"])
        if base["suppliers"].get(p) != scen["suppliers"].get(p)
    ]
    return {
        "cost_before": base["total_cost"], "cost_after": scen["total_cost"],
        "cost_delta": round(scen["total_cost"] - base["total_cost"], 2),
        "risk_before": base["avg_risk"], "risk_after": scen["avg_risk"],
        "risk_delta": round(scen["avg_risk"] - base["avg_risk"], 1),
        "changed_suppliers": changed,
    }


def _part_commodity(part_no):
    for prefix, commodity in COMPONENT_PRICE_MAP.items():
        if part_no.startswith(prefix):
            return commodity
    return None


def run_scenario(classified_bom, kind, cands=None, **params):
    """Run one what-if scenario and return {scenario, baseline, result, delta}.

    kind:
      * "suspend_supplier"  params: supplier_id
      * "commodity_shock"   params: commodity, pct   (e.g. pct=0.15 for +15%)
      * "demand_surge"      params: part_no, factor   (e.g. factor=1.5)
    """
    if cands is None:
        cands = build_cost_risk_candidates(classified_bom)
    base = _plan_summary(_solve(cands))
    scen_cands = copy.deepcopy(cands)
    note = ""

    if kind == "suspend_supplier":
        sid = int(params["supplier_id"])
        dropped = []
        for p in list(scen_cands):
            opts = [o for o in scen_cands[p]["options"]
                    if o["supplier_id"] != sid]
            if not opts:
                dropped.append(p)          # part left with no qualified source
                del scen_cands[p]
            else:
                scen_cands[p]["options"] = opts
        note = f"Suspended supplier {sid}"
        if dropped:
            note += f" — left {len(dropped)} part(s) with NO qualified source: {dropped}"

    elif kind == "commodity_shock":
        commodity = params["commodity"].lower()
        pct = float(params["pct"])
        for p, c in scen_cands.items():
            if _part_commodity(p) == commodity:
                for o in c["options"]:
                    o["cost"] = round(o["cost"] * (1 + pct), 2)
        note = f"{commodity} price {pct:+.0%}"

    elif kind == "demand_surge":
        part_no = params["part_no"]
        factor = float(params["factor"])
        if part_no in scen_cands:
            for o in scen_cands[part_no]["options"]:
                o["cost"] = round(o["cost"] * factor, 2)   # cost ∝ quantity
        note = f"Demand on {part_no} ×{factor:g}"

    else:
        raise ValueError(f"Unknown scenario kind: {kind}")

    scen = _plan_summary(_solve(scen_cands))
    return {"scenario": note, "kind": kind, "params": params,
            "baseline": base, "result": scen, "delta": _delta(base, scen)}
