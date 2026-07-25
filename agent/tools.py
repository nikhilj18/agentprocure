# agent/tools.py
# ─────────────────────────────────────────────────────────────
# Stage 2.1 — the five analytics modules exposed as typed, callable
# "tools" with structured (pydantic) I/O and Anthropic tool specs, so
# the agent orchestrator (Stage 2.5) can call them and read their
# results reliably. Every tool is a pure function with a JSON-
# serializable return; run_tool() validates args and dispatches.
# ─────────────────────────────────────────────────────────────

import os
import sys
from functools import lru_cache
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.module1_classifier import classify_bom as _classify_bom
from modules.module2_supplier import (
    build_supplier_metrics, cluster_suppliers, rank_suppliers_for_part,
)
from modules.module3_cost import (
    forecast_price_arima, _COMMODITY_PRICES, COMMODITY_SERIES,
)
from modules.module4_risk import (
    build_supplier_features, train_svm_classifier, compute_risk_score,
)
from modules.module5_optimizer import (
    score_bom_lines, check_constraints, rebalance,
)
from database.db_connect import run_query


# ── Structured return types ──────────────────────────────────
class ClassificationItem(BaseModel):
    part_no: str
    component_class: str
    rf_confidence: float
    sourcing_trigger: str
    validation_status: str


class ClassificationResult(BaseModel):
    items: list[ClassificationItem]
    cv_accuracy: float = Field(..., description="Out-of-sample CV accuracy")
    class_distribution: dict[str, int]


class SupplierScore(BaseModel):
    supplier_id: int
    supplier_name: str
    country: str
    topsis_score: float
    otif_rate: float
    quality_rate: float
    rank: int


class CostForecast(BaseModel):
    commodity: str
    horizon: int
    point: list[float]
    lower_95: list[float]
    upper_95: list[float]
    unit: str = "USD/MT (FRED series)"


class RiskScore(BaseModel):
    part_no: str
    supplier_id: int
    supplier_name: str
    risk_score: int = Field(..., ge=0, le=100)
    top_factors: list[str]


class SourcingItem(BaseModel):
    part_no: str
    component_class: str
    recommended_supplier: str
    topsis_score: float
    landed_cost: float
    line_value: float
    risk_score: int


class SourcingPlan(BaseModel):
    objective: str
    items: list[SourcingItem]
    total_value: float
    avg_risk: float
    swaps: list[str]


# ── Cached context (rebuilt per process; reset_caches() to clear) ──
@lru_cache(maxsize=1)
def _metrics_df():
    md, _, _ = cluster_suppliers(build_supplier_metrics())
    return md


@lru_cache(maxsize=1)
def _risk_context():
    features = build_supplier_features()
    model, scaler, _, fcols = train_svm_classifier(features)
    return model, scaler, features, fcols


def reset_caches():
    _metrics_df.cache_clear()
    _risk_context.cache_clear()


def _class_for_part(part_no):
    df = run_query(
        "SELECT component_class FROM component_master WHERE part_no=%s",
        params=(part_no,))
    return df["component_class"].iloc[0] if not df.empty else "Commodity"


# ── Tool implementations ─────────────────────────────────────
def classify_bom(bom: list[dict]) -> ClassificationResult:
    """Classify each BOM line as Commodity / Critical / Custom."""
    bom_df = pd.DataFrame(bom)
    result_df, _, cv_acc = _classify_bom(bom_df)
    items = [
        ClassificationItem(
            part_no=r["part_no"], component_class=r["component_class"],
            rf_confidence=float(r.get("rf_confidence", 0.0)),
            sourcing_trigger=r["sourcing_trigger"],
            validation_status=r["validation_status"])
        for _, r in result_df.iterrows()
    ]
    valid = result_df[result_df["validation_status"] == "Valid"]
    dist = valid["component_class"].value_counts().to_dict()
    return ClassificationResult(
        items=items, cv_accuracy=round(float(cv_acc), 4),
        class_distribution={k: int(v) for k, v in dist.items()})


def rank_suppliers(part_no: str,
                   component_class: Optional[str] = None) -> list[SupplierScore]:
    """Rank qualified suppliers for a part via TOPSIS (class-specific weights)."""
    cls = component_class or _class_for_part(part_no)
    top = rank_suppliers_for_part(part_no, cls, _metrics_df())
    if top is None or top.empty:
        return []
    out = []
    for _, r in top.iterrows():
        out.append(SupplierScore(
            supplier_id=int(r["supplier_id"]),
            supplier_name=r["supplier_name"], country=r["country"],
            topsis_score=float(r.get("topsis_score", 0.0)),
            otif_rate=float(r["otif_rate"]),
            quality_rate=float(r["quality_rate"]),
            rank=int(r.get("rank", 0))))
    return out


def forecast_cost(commodity: str, horizon: int = 3) -> CostForecast:
    """Forecast a commodity price `horizon` months ahead with a 95% interval."""
    commodity = commodity.lower().strip()
    if commodity not in COMMODITY_SERIES:
        raise ValueError(
            f"Unknown commodity '{commodity}'. "
            f"Available: {', '.join(COMMODITY_SERIES)}.")
    df = _COMMODITY_PRICES.get(commodity)
    if df is None or df.empty:
        raise ValueError(f"No price series loaded for '{commodity}'.")
    series = df["value"].astype(float).tolist()
    point, lower, upper = forecast_price_arima(series, steps=int(horizon))
    return CostForecast(
        commodity=commodity, horizon=int(horizon),
        point=[round(float(x), 2) for x in point],
        lower_95=[round(float(x), 2) for x in lower],
        upper_95=[round(float(x), 2) for x in upper])


def score_risk(part_no: str, supplier_id: Optional[int] = None) -> RiskScore:
    """Score supply risk (0–100) for a part/supplier with its top factors."""
    model, scaler, features, fcols = _risk_context()
    cls = _class_for_part(part_no)
    if supplier_id is None:
        avl = run_query(
            "SELECT supplier_id FROM approved_vendor_list "
            "WHERE part_no=%s AND qualification_status='Qualified' "
            "ORDER BY supplier_id LIMIT 1", params=(part_no,))
        if avl.empty:
            raise ValueError(f"No qualified supplier for '{part_no}'.")
        supplier_id = int(avl["supplier_id"].iloc[0])
    score, flags = compute_risk_score(
        part_no, int(supplier_id), cls, model, scaler, features, fcols)
    srow = features[features["supplier_id"] == supplier_id]
    sname = srow["supplier_name"].iloc[0] if not srow.empty else f"Supplier {supplier_id}"
    return RiskScore(part_no=part_no, supplier_id=int(supplier_id),
                     supplier_name=sname, risk_score=int(score),
                     top_factors=list(flags)[:5])


def optimize_sourcing(bom: list[dict], objective: str = "balanced",
                      constraints: Optional[dict] = None) -> SourcingPlan:
    """Produce a constraint-aware sourcing plan for one objective."""
    if objective not in ("balanced", "lowest_cost", "lowest_risk"):
        raise ValueError(
            "objective must be balanced / lowest_cost / lowest_risk.")
    classified, _, _ = _classify_bom(pd.DataFrame(bom))
    recs = score_bom_lines(classified, objective)
    recs, swaps = rebalance(recs, check_constraints(recs))
    items = [
        SourcingItem(
            part_no=r["part_no"], component_class=r["component_class"],
            recommended_supplier=r["recommended_supplier"],
            topsis_score=float(r.get("topsis_score", 0.0)),
            landed_cost=float(r["landed_cost"]),
            line_value=float(r["line_value"]),
            risk_score=int(r["risk_score"]))
        for r in recs
    ]
    total = round(sum(i.line_value for i in items), 2)
    avg_risk = round(sum(i.risk_score for i in items) / len(items), 1) if items else 0.0
    return SourcingPlan(objective=objective, items=items, total_value=total,
                        avg_risk=avg_risk, swaps=swaps)


# ── Anthropic tool specs + dispatcher ────────────────────────
_BOM_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "part_no": {"type": "string"},
            "quantity_required": {"type": "integer"},
        },
        "required": ["part_no", "quantity_required"],
    },
}

TOOL_SPECS = [
    {"name": "classify_bom",
     "description": "Classify each BOM line as Commodity/Critical/Custom "
                    "(Random Forest). Returns per-part class + CV accuracy.",
     "input_schema": {"type": "object",
                      "properties": {"bom": _BOM_SCHEMA},
                      "required": ["bom"]}},
    {"name": "rank_suppliers",
     "description": "Rank qualified suppliers for a part via TOPSIS with "
                    "class-specific weights. Returns top suppliers with scores.",
     "input_schema": {"type": "object",
                      "properties": {
                          "part_no": {"type": "string"},
                          "component_class": {"type": "string",
                              "enum": ["Commodity", "Critical", "Custom"]}},
                      "required": ["part_no"]}},
    {"name": "forecast_cost",
     "description": "Forecast a commodity price (copper or aluminum) N months "
                    "ahead with a 95% prediction interval (ARIMA on FRED data).",
     "input_schema": {"type": "object",
                      "properties": {
                          "commodity": {"type": "string",
                              "enum": list(COMMODITY_SERIES)},
                          "horizon": {"type": "integer", "minimum": 1,
                                      "maximum": 12}},
                      "required": ["commodity"]}},
    {"name": "score_risk",
     "description": "Score supply risk (0-100) for a part (optionally a specific "
                    "supplier) with the top contributing factors.",
     "input_schema": {"type": "object",
                      "properties": {
                          "part_no": {"type": "string"},
                          "supplier_id": {"type": "integer"}},
                      "required": ["part_no"]}},
    {"name": "optimize_sourcing",
     "description": "Produce a constraint-aware sourcing plan for an objective "
                    "(balanced / lowest_cost / lowest_risk).",
     "input_schema": {"type": "object",
                      "properties": {
                          "bom": _BOM_SCHEMA,
                          "objective": {"type": "string",
                              "enum": ["balanced", "lowest_cost", "lowest_risk"]},
                          "constraints": {"type": "object"}},
                      "required": ["bom"]}},
]

_DISPATCH = {
    "classify_bom": classify_bom,
    "rank_suppliers": rank_suppliers,
    "forecast_cost": forecast_cost,
    "score_risk": score_risk,
    "optimize_sourcing": optimize_sourcing,
}


def run_tool(name: str, args: dict) -> dict:
    """Validate args against the tool and return a JSON-serializable result.

    Raises KeyError for an unknown tool; ValueError for bad inputs.
    """
    if name not in _DISPATCH:
        raise KeyError(f"Unknown tool: {name}")
    result = _DISPATCH[name](**(args or {}))
    if isinstance(result, BaseModel):
        return result.model_dump()
    if isinstance(result, list):
        return {"result": [r.model_dump() if isinstance(r, BaseModel) else r
                           for r in result]}
    return {"result": result}
