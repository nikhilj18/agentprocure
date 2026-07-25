# modules/module4_risk.py  (UPDATED — Smarter SVM Labels)
# WHAT CHANGED:
#   OLD: Binary rule — OTIF >= 88% AND quality >= 92% = Reliable
#   NEW: Composite weighted score on 5 dimensions before thresholding
#        + Lead time TREND (improving vs degrading over time)
#        + Price stability score
#        + Reject rate trajectory
#   This produces more nuanced, defensible ground truth labels
#   that reflect how procurement professionals actually assess suppliers.
#
# Run standalone test: python3 modules/module4_risk.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

from database.db_connect import run_query
from modules.evaluation import (
    RANDOM_SEED, evaluate_classifier, evaluate_baselines, lift_over_majority,
)

np.random.seed(RANDOM_SEED)

SVM_FEATURE_COLS = [
    'otif_rate', 'quality_rate', 'avg_lead_time',
    'lead_time_std', 'price_cv', 'avg_reject_rate',
    'otif_trend', 'quality_trend', 'price_stab_score',
]
RELIABILITY_CLASS_NAMES = ['Unreliable', 'Reliable']  # label 0 / 1


# ─────────────────────────────────────────────
# STEP 1: BUILD SUPPLIER FEATURES
# ─────────────────────────────────────────────
def build_supplier_features():
    """
    Builds feature table from PO history.
    Now includes trend features split across two time halves
    to capture whether a supplier is improving or degrading.
    """
    # Overall metrics
    sql_overall = """
        SELECT
            s.supplier_id,
            s.supplier_name,
            s.country,
            s.region,
            s.iso_certified,
            COUNT(p.po_line_id)                              AS order_count,
            AVG(CASE WHEN p.on_time_flag THEN 1.0
                     ELSE 0.0 END)                           AS otif_rate,
            AVG(CASE WHEN p.quality_status='Pass'
                     THEN 1.0 ELSE 0.0 END)                  AS quality_rate,
            AVG(p.actual_delivery_date - p.po_date)          AS avg_lead_time,
            STDDEV(p.actual_delivery_date - p.po_date)       AS lead_time_std,
            STDDEV(p.unit_price) / NULLIF(AVG(p.unit_price),0) AS price_cv,
            AVG(CAST(p.reject_quantity AS FLOAT) /
                NULLIF(p.quantity, 0))                       AS avg_reject_rate
        FROM supplier_master s
        JOIN po_history p ON s.supplier_id = p.supplier_id
        GROUP BY s.supplier_id, s.supplier_name,
                 s.country, s.region, s.iso_certified
        HAVING COUNT(p.po_line_id) >= 5
        ORDER BY s.supplier_id
    """
    df = run_query(sql_overall)

    # First-half metrics (Jan–Jun) for trend calculation
    sql_h1 = """
        SELECT
            supplier_id,
            AVG(CASE WHEN on_time_flag THEN 1.0 ELSE 0.0 END) AS otif_h1,
            AVG(CASE WHEN quality_status='Pass'
                     THEN 1.0 ELSE 0.0 END)                   AS qual_h1
        FROM po_history
        WHERE EXTRACT(MONTH FROM po_date) <= 6
        GROUP BY supplier_id
    """
    h1 = run_query(sql_h1)

    # Second-half metrics (Jul–Dec) for trend calculation
    sql_h2 = """
        SELECT
            supplier_id,
            AVG(CASE WHEN on_time_flag THEN 1.0 ELSE 0.0 END) AS otif_h2,
            AVG(CASE WHEN quality_status='Pass'
                     THEN 1.0 ELSE 0.0 END)                   AS qual_h2
        FROM po_history
        WHERE EXTRACT(MONTH FROM po_date) > 6
        GROUP BY supplier_id
    """
    h2 = run_query(sql_h2)

    # Merge trend data
    df = df.merge(h1, on='supplier_id', how='left')
    df = df.merge(h2, on='supplier_id', how='left')

    # Fill nulls
    for col in ['otif_rate','quality_rate','avg_lead_time','lead_time_std',
                'price_cv','avg_reject_rate']:
        defaults = {'otif_rate':0.5,'quality_rate':0.5,'avg_lead_time':45.0,
                    'lead_time_std':10.0,'price_cv':0.10,'avg_reject_rate':0.05}
        df[col] = df[col].fillna(defaults.get(col, 0.0)).astype(float)

    for col in ['otif_h1','otif_h2','qual_h1','qual_h2']:
        df[col] = df[col].fillna(df['otif_rate'] if 'otif' in col
                                 else df['quality_rate']).astype(float)

    df['order_count'] = df['order_count'].fillna(0).astype(int)

    # ── TREND FEATURES ─────────────────────────────────────────
    # Positive = improving, Negative = degrading
    df['otif_trend']    = df['otif_h2']  - df['otif_h1']
    df['quality_trend'] = df['qual_h2']  - df['qual_h1']

    # ── COMPOSITE LABEL SCORING ────────────────────────────────
    # Instead of a hard binary rule, we score each supplier
    # on 5 dimensions (0-1 each) with different weights.
    # Final composite >= 0.65 = Reliable, < 0.65 = Unreliable.
    #
    # Dimension weights:
    #   OTIF rate:        30% — most important delivery signal
    #   Quality rate:     25% — product quality
    #   Lead time std:    15% — predictability (lower = better)
    #   Price stability:  15% — consistent pricing (lower CV = better)
    #   OTIF trend:       15% — is supplier improving or degrading?

    # Normalize lead_time_std: 0 std = 1.0 score, 30+ std = 0.0
    df['lt_std_score'] = np.clip(1.0 - df['lead_time_std'] / 30.0, 0.0, 1.0)

    # Normalize price_cv: 0 CV = 1.0 score, 0.3+ CV = 0.0
    df['price_stab_score'] = np.clip(1.0 - df['price_cv'] / 0.30, 0.0, 1.0)

    # Normalize OTIF trend: +0.2 = fully improving, -0.2 = fully degrading
    df['trend_score'] = np.clip(
        (df['otif_trend'] + 0.20) / 0.40, 0.0, 1.0)

    # Composite score
    df['composite_score'] = (
        0.30 * df['otif_rate'] +
        0.25 * df['quality_rate'] +
        0.15 * df['lt_std_score'] +
        0.15 * df['price_stab_score'] +
        0.15 * df['trend_score']
    ).round(4)

    # Label: 1 = Reliable if composite >= threshold
    # Adaptive: if fixed threshold gives only 1 class, use median split
    threshold = 0.65
    labels = (df['composite_score'] >= threshold).astype(int)
    if labels.nunique() < 2:
        threshold = df['composite_score'].median()
        labels = (df['composite_score'] >= threshold).astype(int)
    df['label'] = labels

    return df


# ─────────────────────────────────────────────
# STEP 2: TRAIN SVM
# ─────────────────────────────────────────────
def _svm_estimator(seed=RANDOM_SEED):
    """Single source of truth for the SVM hyper-parameters. Uses
    class_weight='balanced' because the reliability labels are
    imbalanced (Task 1.2)."""
    return SVC(kernel='rbf', C=1.0, gamma='scale', probability=True,
               class_weight='balanced', random_state=seed)


def _svm_xy(features_df):
    """Build (X, y) with the degenerate-label fallback (if the composite
    threshold yields a single class, split at the median)."""
    X = features_df[SVM_FEATURE_COLS].values
    y = features_df['label'].values
    if len(np.unique(y)) < 2:
        ranked = features_df['composite_score'].values.argsort()
        y = np.zeros(len(ranked), dtype=int)
        y[ranked[len(ranked) // 2:]] = 1
    return X, y


def train_svm_classifier(features_df, seed=RANDOM_SEED):
    """Fit the FINAL (deployed) SVM on ALL data for live predictions.

    Kept separate from evaluate_svm_cv() (out-of-sample). We do NOT
    return in-sample accuracy here — the 3rd tuple slot is retained
    for backward compatibility and is intentionally None.
    """
    X, y = _svm_xy(features_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = _svm_estimator(seed)
    model.fit(X_scaled, y)
    return model, scaler, None, SVM_FEATURE_COLS


def evaluate_svm_cv(features_df, seed=RANDOM_SEED):
    """Out-of-sample, cross-validated evaluation of the SVM risk model
    (Tasks 1.1–1.3). Scaling is inside the CV pipeline to avoid leakage.
    """
    X, y = _svm_xy(features_df)
    pipe = make_pipeline(StandardScaler(), _svm_estimator(seed))
    metrics = evaluate_classifier(
        pipe, X, y, class_names=RELIABILITY_CLASS_NAMES, seed=seed)
    metrics['baselines'] = evaluate_baselines(X, y, seed=seed)
    metrics['lift_over_majority'] = lift_over_majority(
        metrics['accuracy_mean'], metrics['baselines'])
    return metrics

def predict_reliability(supplier_id, model, scaler, features_df, feature_cols):
    row = features_df[features_df['supplier_id'] == supplier_id]
    if row.empty:
        return 'Unknown', 0.5

    X        = row[feature_cols].values
    X_scaled = scaler.transform(X)
    pred     = model.predict(X_scaled)[0]
    proba    = model.predict_proba(X_scaled)[0]
    conf     = proba.max()

    return ('Reliable' if pred == 1 else 'Unreliable'), round(float(conf), 3)


# ─────────────────────────────────────────────
# STEP 4: TRANSPARENT, SIGNAL-DRIVEN RISK (Stage 2.2)
# ─────────────────────────────────────────────
# Illustrative static country-risk scores (0 = low, 1 = high). A real
# system would source these from an index (e.g. supply-chain / political
# risk). Documented as illustrative — not a claim about any country.
COUNTRY_RISK = {
    'USA': 0.10, 'Germany': 0.15, 'South Korea': 0.30, 'India': 0.40,
    'Taiwan': 0.45, 'China': 0.50, 'Vietnam': 0.50,
}
_DEFAULT_COUNTRY_RISK = 0.45

# Composite weights (sum to 1.0). Documented so the score is auditable.
RISK_WEIGHTS = {
    'single_source': 0.28,   # HHI concentration over qualified suppliers
    'otif':          0.20,   # 1 - on-time-in-full rate
    'lead_time':     0.16,   # lead-time variability (std)
    'price_vol':     0.14,   # unit-price volatility (CV)
    'geo':           0.12,   # country concentration / country risk
    'quality':       0.10,   # 1 - quality pass rate
}


def part_supplier_hhi(part_no):
    """Herfindahl-Hirschman Index of sourcing concentration for a part,
    from real PO-volume shares across its qualified suppliers.

    HHI in (0, 1]: 1.0 = single source (max concentration); 1/n for n
    equal suppliers. Falls back to equal shares over qualified AVL
    suppliers when there is no PO history yet."""
    po = run_query(
        "SELECT supplier_id, SUM(quantity) AS q FROM po_history "
        "WHERE part_no=%s GROUP BY supplier_id", params=(part_no,))
    if not po.empty and po['q'].sum() > 0:
        shares = (po['q'] / po['q'].sum()).values
        return float((shares ** 2).sum())
    avl = run_query(
        "SELECT COUNT(*) AS n FROM approved_vendor_list "
        "WHERE part_no=%s AND qualification_status='Qualified'",
        params=(part_no,))
    n = int(avl['n'].iloc[0]) if not avl.empty else 0
    return 1.0 if n <= 1 else 1.0 / n


def _clip01(x):
    return max(0.0, min(1.0, float(x)))


def compute_risk_signals(part_no, supplier_id, component_class,
                         features_df=None):
    """Transparent supply-risk score (0-100) from REAL PO-history signals
    (Stage 2.2) — replaces the synthetic SVM-label-driven score as the
    primary risk. Returns (score, flags, breakdown) where breakdown maps
    each signal to its 0-1 risk value and weighted point contribution.

    Signals (each normalized so 1.0 = worst):
      single_source : HHI of PO-volume concentration across suppliers
      otif          : 1 - on-time-in-full rate
      lead_time     : lead-time std / 25 (clipped)
      price_vol     : unit-price CV / 0.25 (clipped)
      geo           : static country-risk score for the supplier's country
      quality       : 1 - quality pass rate
    A lifecycle penalty (EOL/Obsolete/NRND) and a critical-single-source
    bump are added on top of the weighted composite."""
    if features_df is None:
        features_df = build_supplier_features()
    sup_row = features_df[features_df['supplier_id'] == supplier_id]
    if sup_row.empty:
        return 75, ['supplier_not_in_performance_history'], {}
    sup = sup_row.iloc[0]

    hhi = part_supplier_hhi(part_no)
    signals = {
        'single_source': _clip01(hhi),
        'otif':          _clip01(1.0 - float(sup['otif_rate'])),
        'lead_time':     _clip01(float(sup['lead_time_std']) / 25.0),
        'price_vol':     _clip01(float(sup['price_cv']) / 0.25),
        'geo':           COUNTRY_RISK.get(sup['country'], _DEFAULT_COUNTRY_RISK),
        'quality':       _clip01(1.0 - float(sup['quality_rate'])),
    }
    breakdown = {k: {'risk': round(v, 3),
                     'points': round(100 * RISK_WEIGHTS[k] * v, 1)}
                 for k, v in signals.items()}
    score = sum(b['points'] for b in breakdown.values())

    flags = []
    # Human-readable flags for the largest contributors.
    labels = {
        'single_source': lambda v: (f"single_source (HHI={v:.2f})" if v > 0.9
                                     else f"sourcing_concentration (HHI={v:.2f})"),
        'otif':      lambda v: f"low_otif ({(1-v)*100:.0f}% on-time)",
        'lead_time': lambda v: f"lead_time_variability (std~{v*25:.0f}d)",
        'price_vol': lambda v: f"price_volatility (CV={v*0.25:.0%})",
        'geo':       lambda v: f"country_risk ({sup['country']}, {v:.2f})",
        'quality':   lambda v: f"quality_shortfall ({(1-v)*100:.0f}% pass)",
    }
    for k, v in sorted(signals.items(), key=lambda kv: -breakdown[kv[0]]['points']):
        if breakdown[k]['points'] >= 4:
            flags.append(labels[k](v))

    # Lifecycle penalty (real component attribute).
    lc = run_query("SELECT lifecycle_status FROM component_master WHERE part_no=%s",
                   params=(part_no,))
    if not lc.empty:
        status = lc['lifecycle_status'].iloc[0]
        if status in ('EOL', 'Obsolete'):
            score += 10
            flags.append(f'lifecycle_{status.lower()}')
        elif status == 'NRND':
            score += 5
            flags.append('lifecycle_nrnd')
    # Critical single-source escalation.
    if component_class == 'Critical' and signals['single_source'] > 0.9:
        score += 5
        flags.append('critical_single_source')

    score = int(min(100, round(score)))
    if not flags:
        flags.append('no_significant_risk')
    return score, flags, breakdown


def compute_risk_score(part_no, supplier_id, component_class,
                       model=None, scaler=None, features_df=None,
                       feature_cols=None):
    """0-100 supply-risk score. As of Stage 2.2 this delegates to the
    transparent, PO-history-derived composite (compute_risk_signals).
    The SVM (model/scaler) is retained only as an optional comparison and
    no longer drives the score. Signature is unchanged for callers."""
    score, flags, _ = compute_risk_signals(
        part_no, supplier_id, component_class, features_df)
    return score, flags


# ─────────────────────────────────────────────
# PORTFOLIO RISK CHECK
# ─────────────────────────────────────────────
def check_portfolio_risk(bom_with_suppliers, total_bom_value):
    portfolio_flags = []
    sup_value = bom_with_suppliers.groupby('supplier_name')['line_value'].sum()
    sup_pct   = (sup_value / total_bom_value * 100).round(1)

    for sup, pct in sup_pct.items():
        if pct > 30:
            portfolio_flags.append(
                f'concentration_risk: {sup} = {pct:.1f}% of BOM value')

    geo_value = bom_with_suppliers.groupby('country')['line_value'].sum()
    geo_pct   = (geo_value / total_bom_value * 100).round(1)

    for country, pct in geo_pct.items():
        if pct > 60:
            portfolio_flags.append(
                f'geo_concentration: {country} = {pct:.1f}% of BOM value')

    unique_regions = bom_with_suppliers['region'].nunique()
    if unique_regions < 2:
        portfolio_flags.append('insufficient_geographic_diversity')

    concentration = {
        'supplier_concentration': sup_pct.to_dict(),
        'geo_concentration':      geo_pct.to_dict(),
        'unique_regions':         unique_regions
    }
    return portfolio_flags, concentration


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*65)
    print("  Module 4 — Risk Assessment + Smarter SVM Labels Test")
    print("="*65)

    features_df = build_supplier_features()
    model, scaler, _, f_cols = train_svm_classifier(features_df)
    ev = evaluate_svm_cv(features_df)
    std_txt = f" ± {ev['accuracy_std']:.1%}" if ev['accuracy_std'] is not None else ""
    print(f"\n🤖 SVM — deployed fit on all data; out-of-sample "
          f"CV accuracy: {ev['accuracy_mean']:.1%}{std_txt} ({ev['cv']})")
    print(f"   Balanced accuracy : {ev['balanced_accuracy']:.1%}")
    print(f"   Macro-F1          : {ev['f1_macro']:.3f}")
    print(f"   Majority baseline : {ev['baselines']['majority_class']['accuracy']:.1%}"
          f"  →  lift +{ev['lift_over_majority']:.3f}")
    print(f"   Label method: composite weighted score (5 dimensions)")
    print(f"   Threshold: composite >= 0.65 = Reliable")
    print(f"\n{ev['classification_report']}")

    # Show composite scores vs old binary rule
    print(f"\n📊 Composite Scoring vs Old Binary Rule:")
    print(f"  {'Supplier':<28} {'OTIF':>6} {'Qual':>6} "
          f"{'Trend':>7} {'Comp':>6} {'Label':<12} {'Old Rule'}")
    print("  " + "-"*80)

    for _, row in features_df.sort_values(
            'composite_score', ascending=False).iterrows():
        # Old binary rule
        old_label = "Reliable" if (row['otif_rate'] >= 0.88 and
                                    row['quality_rate'] >= 0.92) \
                    else "Unreliable"
        new_label = "Reliable" if row['label'] == 1 else "Unreliable"
        changed   = " ← changed" if old_label != new_label else ""
        trend_str = f"+{row['otif_trend']:.0%}" if row['otif_trend'] >= 0 \
                    else f"{row['otif_trend']:.0%}"
        icon      = "✅" if new_label == "Reliable" else "❌"
        print(f"  {icon} {row['supplier_name']:<28} "
              f"{row['otif_rate']:>6.0%} "
              f"{row['quality_rate']:>6.0%} "
              f"{trend_str:>7} "
              f"{row['composite_score']:>6.3f} "
              f"{new_label:<12} {old_label}{changed}")

    # Test risk scores
    print(f"\n🎯 Risk Scores (with trend-aware labels):")
    test_cases = [
        ('RES-0402-10K',  1,  'Commodity'),
        ('IGBT-G4PC50W',  9,  'Critical'),
        ('ASM-INV-1KW',   5,  'Custom'),
        ('IGBT-FGA25N120',17, 'Critical'),
    ]
    for pno, sid, cls in test_cases:
        score, flags = compute_risk_score(
            pno, sid, cls, model, scaler, features_df, f_cols)
        sup_name = features_df[features_df['supplier_id']==sid
                               ]['supplier_name'].values
        sup_name = sup_name[0] if len(sup_name) > 0 else f"Supplier {sid}"
        icon     = "🟢" if score < 30 else "🟡" if score < 60 else "🔴"
        flag_str = ', '.join(flags[:2])
        print(f"  {icon} {pno:<22} {sup_name:<25} {score:>4}  {flag_str}")

    print(f"\n✅ Module 4 with smarter SVM labels complete!\n")