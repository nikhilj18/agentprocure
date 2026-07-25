#!/usr/bin/env python3
# evaluate.py
# ─────────────────────────────────────────────────────────────
# Single, seeded, reproducible evaluation entry point (Task 1.7).
#
# Runs the whole AgentProcure pipeline on the canonical sample BOM
# and regenerates results/metrics_summary.md *programmatically* from
# the computed numbers, so the report can never drift from reality.
#
# Usage:
#     python evaluate.py            # or: make eval
#
# Backend: defaults to the server-less SQLite fixture. If the fixture
# is empty it is populated automatically (seeded, so it's reproducible).
# Running twice with the same seed produces byte-identical output.
#
# NOTE: This is the reproducible *harness*. The metric upgrades from
# Part 1 (cross-validated / imbalance-aware accuracy, naive baselines,
# ARIMA MASE + intervals, confusion matrices) land in Tasks 1.1–1.4 and
# will be wired into this same file.
# ─────────────────────────────────────────────────────────────

import os
import sys
import warnings

warnings.filterwarnings("ignore")

# Deterministic + server-less by default, before any module import.
RANDOM_SEED = 42
os.environ.setdefault("DB_BACKEND", "sqlite")

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

np.random.seed(RANDOM_SEED)

from database.db_connect import run_query, get_backend
from modules.evaluation import save_confusion_matrix
from modules.module1_classifier import (
    classify_bom, load_component_data, engineer_features, evaluate_classifier_cv,
)
from modules.module3_cost import evaluate_arima_full
from modules.module4_risk import build_supplier_features, evaluate_svm_cv
from modules.module5_optimizer import (
    generate_pareto_scenarios,
    compute_cost_savings_vs_baseline,
    plot_pareto_frontier,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

SAMPLE_BOM_PATH = os.path.join(_REPO_ROOT, "sample_bom.csv")
METRICS_PATH = os.path.join(_REPO_ROOT, "results", "metrics_summary.md")


def _ensure_data():
    """Populate the SQLite fixture if it's empty (seeded => reproducible)."""
    try:
        n = int(run_query("SELECT COUNT(*) AS n FROM component_master")["n"].iloc[0])
    except Exception:
        n = 0
    if n == 0:
        print("  Fixture empty — generating synthetic data (seeded)...")
        from synthetic_data import generate_data as gd

        parts = gd.generate_components()
        sup_df = gd.generate_suppliers()
        gd.generate_avl(parts, sup_df)
        gd.generate_po_history(parts, sup_df)


def _dataset_counts():
    counts = {}
    for t in ("component_master", "supplier_master",
              "approved_vendor_list", "po_history"):
        counts[t] = int(run_query(f"SELECT COUNT(*) AS n FROM {t}")["n"].iloc[0])
    return counts


def evaluate():
    np.random.seed(RANDOM_SEED)
    print(f"AgentProcure evaluation (backend={get_backend()}, seed={RANDOM_SEED})")
    print("=" * 60)

    _ensure_data()
    counts = _dataset_counts()

    bom = pd.read_csv(SAMPLE_BOM_PATH)

    # ── Module 1: classification ──────────────────────────────
    classified, importance, rf_acc = classify_bom(bom)
    valid = classified[classified["validation_status"] == "Valid"]
    class_dist = valid["component_class"].value_counts(normalize=True).mul(100).round(1)
    top_feats = importance.head(2)["feature"].tolist()

    # Out-of-sample, cross-validated evaluation of the RF classifier.
    comp_feat, feat_cols, _ = engineer_features(load_component_data())
    rf_eval = evaluate_classifier_cv(comp_feat, feat_cols)
    save_confusion_matrix(
        rf_eval["confusion_matrix"], rf_eval["confusion_labels"],
        os.path.join(RESULTS_DIR, "rf_confusion_matrix.png"),
        "Random Forest — cross-validated confusion matrix")

    # ── Module 3: ARIMA backtest (MAPE + MASE vs naive) ───────
    arima = evaluate_arima_full(holdout=3)
    mapes = [r["mape"] for r in arima.values() if r["mape"] is not None]
    avg_mape = round(float(np.mean(mapes)), 2) if mapes else None

    # ── Module 4: SVM risk — out-of-sample cross-validated ────
    features_df = build_supplier_features()
    svm_eval = evaluate_svm_cv(features_df)
    label_counts = np.bincount(features_df["label"].values, minlength=2)
    save_confusion_matrix(
        svm_eval["confusion_matrix"], svm_eval["confusion_labels"],
        os.path.join(RESULTS_DIR, "svm_confusion_matrix.png"),
        "SVM risk model — cross-validated confusion matrix")

    # ── Module 5: scenarios + cost savings + MILP Pareto frontier ─
    scenarios = generate_pareto_scenarios(classified)
    savings = compute_cost_savings_vs_baseline(classified)
    _, frontier = plot_pareto_frontier(
        classified, os.path.join(RESULTS_DIR, "pareto_frontier.png"),
        concentration_cap=0.5)
    balanced = scenarios["balanced"]
    bal_df = pd.DataFrame(balanced["recommendations"])
    avg_risk = float(bal_df["risk_score"].mean())
    high = int((bal_df["risk_score"] >= 60).sum())
    med = int(((bal_df["risk_score"] >= 30) & (bal_df["risk_score"] < 60)).sum())
    low = int((bal_df["risk_score"] < 30).sum())
    total_value = float(bal_df["line_value"].sum())
    avg_landed = float(bal_df["landed_cost"].mean())
    anomalies = int(bal_df["is_price_anomaly"].sum())

    metrics = dict(
        counts=counts,
        n_parts=len(classified),
        n_invalid=int((classified["validation_status"] != "Valid").sum()),
        rf_acc=rf_acc,
        rf_eval=rf_eval,
        class_dist=class_dist.to_dict(),
        top_feats=top_feats,
        arima=arima,
        avg_mape=avg_mape,
        svm_eval=svm_eval,
        label_counts=label_counts.tolist(),
        scenarios={k: (v["total_value"], v["avg_risk"], len(v["swap_log"]))
                   for k, v in scenarios.items()},
        avg_risk=avg_risk, high=high, med=med, low=low,
        total_value=total_value, avg_landed=avg_landed, anomalies=anomalies,
        savings=savings, frontier=frontier,
    )
    return metrics


def _cv_rows(ev, model_name):
    """Markdown table rows for a cross-validated evaluation dict."""
    std = f" ± {ev['accuracy_std']:.1%}" if ev["accuracy_std"] is not None else ""
    maj = ev["baselines"]["majority_class"]["accuracy"]
    strat = ev["baselines"]["stratified"]["accuracy"]
    return "\n".join([
        f"| CV accuracy ({ev['cv']}, out-of-sample) | {ev['accuracy_mean']:.1%}{std} |",
        f"| Balanced accuracy | {ev['balanced_accuracy']:.1%} |",
        f"| Macro-F1 / Weighted-F1 | {ev['f1_macro']:.3f} / {ev['f1_weighted']:.3f} |",
        f"| Majority-class baseline | {maj:.1%} |",
        f"| Stratified baseline | {strat:.1%} |",
        f"| **Lift over majority baseline** | **+{ev['lift_over_majority']:.3f}** |",
    ])


def render_markdown(m):
    c = m["counts"]
    dist = " · ".join(f"{k} {v}%" for k, v in sorted(m["class_dist"].items()))
    arima_rows = "\n".join(
        f"| {name} | {r['mape']:.2f}% | {r['mase_arima']} | {r['mase_naive']} "
        f"| {r['order']} | {r['adf_pvalue']} | {r['backtest_window']} |"
        for name, r in m["arima"].items()
    )
    scen_rows = "\n".join(
        f"| {name} | ${tv:,.2f} | {ar:.1f} | {sw} |"
        for name, (tv, ar, sw) in m["scenarios"].items()
    )
    sv = m["savings"]
    lines = [
        "# AgentProcure — Results Summary",
        "",
        "> **Auto-generated by `python evaluate.py` — do not edit by hand.**",
        "> Deterministic (seed = 42) on the server-less SQLite fixture and the",
        "> canonical `sample_bom.csv`. Re-run to regenerate.",
        "",
        f"Dataset: {c['component_master']} components · {c['supplier_master']} suppliers "
        f"· {c['approved_vendor_list']} AVL entries · {c['po_history']} PO history records.",
        "",
        "> **Data & evaluation caveat:** the dataset is synthetic "
        "(`synthetic_data/generate_data.py`). Component classes are a hardcoded "
        "column and risk labels derive from a rule-based composite score, so these "
        "metrics demonstrate pipeline correctness, not real-world predictive "
        "validity. See the README \"Data & Evaluation Caveats\" section.",
        "",
        "## Module 1 — BOM Classification (Random Forest)",
        "",
        "Out-of-sample, cross-validated (never in-sample). Confusion matrix: "
        "`results/rf_confusion_matrix.png`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        _cv_rows(m["rf_eval"], "RF"),
        f"| Total parts classified (sample BOM) | {m['n_parts']} |",
        f"| Invalid parts | {m['n_invalid']} |",
        f"| Class distribution (valid) | {dist} |",
        f"| Top feature drivers | `{'`, `'.join(m['top_feats'])}` |",
        "",
        "## Module 3 — Cost Analysis (ARIMA + FRED)",
        "",
        "Walk-forward backtest (3-month holdout) with a naive persistence "
        "baseline. **MASE < 1 means ARIMA beats a one-step naive forecast**; "
        "order chosen by AIC (`auto_arima`), differencing justified by ADF.",
        "",
        "| Series | MAPE | ARIMA MASE | naive MASE | order (p,d,q) | ADF p | window (mo) |",
        "|---|---|---|---|---|---|---|",
        arima_rows,
        "",
        f"Average ARIMA MAPE: **{m['avg_mape']:.2f}%**. Note the MASE values > 1: "
        "over a 3-month horizon ARIMA only marginally beats persistence for copper "
        "and slightly trails it for aluminum — the forecast's real value is the "
        "95% prediction interval (shown on the dashboard cost chart), not point "
        "accuracy.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total BOM value (balanced) | ${m['total_value']:,.2f} |",
        f"| Average landed cost / part | ${m['avg_landed']:.4f} |",
        f"| Price anomalies flagged | {m['anomalies']} |",
        "",
        "## Module 4 — Risk Assessment (SVM)",
        "",
        "Out-of-sample, cross-validated. Confusion matrix: "
        "`results/svm_confusion_matrix.png`. The SVM uses "
        "`class_weight='balanced'`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        _cv_rows(m["svm_eval"], "SVM"),
        f"| Reliability label balance (Unreliable / Reliable) | {m['label_counts'][0]} / {m['label_counts'][1]} |",
        f"| Average risk score (balanced) | {m['avg_risk']:.1f} / 100 |",
        f"| High / Medium / Low risk parts | {m['high']} / {m['med']} / {m['low']} |",
        "",
        "> With only ~17 suppliers and near-separable rule-based labels, even "
        "cross-validated accuracy is optimistic — hence the balanced-accuracy, "
        "macro-F1, and baseline-lift columns. **As of Stage 2.2 the 0–100 risk "
        "score is no longer SVM-driven**: it is a transparent weighted composite "
        "of real PO-history signals (single-source HHI, OTIF, lead-time variance, "
        "price volatility, country risk, quality). The SVM is retained only as an "
        "optional reliability comparison, evaluated here.",
        "",
        "## Module 5 — Sourcing Optimizer",
        "",
        "Legacy greedy scenarios (kept for the dashboard):",
        "| Scenario | Total value | Avg risk | Swaps |",
        "|---|---|---|---|",
        scen_rows,
        "",
        "**MILP cost-vs-risk Pareto frontier (Stage 2.4)** — `PuLP`, "
        "one-supplier-per-part + a 50% concentration cap, weight swept 0→1. "
        "Plot: `results/pareto_frontier.png`.",
        "",
        "| weight (cost) | total cost | avg risk |",
        "|---|---|---|",
        "\n".join(f"| {p['weight']} | ${p['total_cost']:,.2f} | {p['avg_risk']} |"
                  for p in m["frontier"]) or "| — | — | — |",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Baseline / optimized landed total | ${sv['baseline_total']:,.2f} / ${sv['optimized_total']:,.2f} |",
        f"| Cost savings vs. worst-case qualified supplier | ${sv['savings']:,.2f} ({sv['savings_pct']}%) |",
        "",
    ]
    return "\n".join(lines)


def main():
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    m = evaluate()
    md = render_markdown(m)
    with open(METRICS_PATH, "w") as f:
        f.write(md)

    # RL bandit learning curve (seeded, DB-free).
    from modules.rl_weight_optimizer import plot_learning_curve
    plot_learning_curve(os.path.join(RESULTS_DIR, "rl_learning_curve.png"))
    rf, svm = m["rf_eval"], m["svm_eval"]
    print("\n" + "=" * 60)
    print(f"Wrote {os.path.relpath(METRICS_PATH, _REPO_ROOT)}")
    print(f"  RF  CV acc={rf['accuracy_mean']:.3f} bal={rf['balanced_accuracy']:.3f} "
          f"macroF1={rf['f1_macro']:.3f} lift=+{rf['lift_over_majority']:.3f}")
    print(f"  SVM CV acc={svm['accuracy_mean']:.3f} bal={svm['balanced_accuracy']:.3f} "
          f"macroF1={svm['f1_macro']:.3f} lift=+{svm['lift_over_majority']:.3f}")
    print(f"  ARIMA avg MAPE={m['avg_mape']}% | cost savings vs worst-case="
          f"${m['savings']['savings']:,.2f} ({m['savings']['savings_pct']}%)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
