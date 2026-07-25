# modules/explain.py
# ─────────────────────────────────────────────────────────────
# Stage 2.3 — explainability.
#
# * RF classifier: SHAP (TreeExplainer) → the top features driving each
#   part's Commodity/Critical/Custom prediction.
# * Risk model: already a transparent weighted composite, so its own
#   per-signal breakdown (compute_risk_signals) IS the explanation — we
#   expose it directly rather than approximating it with SHAP.
#
# SHAP values are cached so the dashboard stays responsive.
# ─────────────────────────────────────────────────────────────

import os
import sys
from functools import lru_cache

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.module1_classifier import (
    load_component_data, engineer_features, train_classifier,
)

_FEATURE_LABELS = {
    'category_enc': 'category',
    'sub_category_enc': 'sub-category',
    'unit_cost_avg': 'unit cost',
    'weight_class_enc': 'weight class',
    'lifecycle_status_enc': 'lifecycle status',
}


@lru_cache(maxsize=1)
def _rf_explainer():
    """Build (and cache) the deployed RF + a SHAP TreeExplainer over the
    component feature matrix."""
    import shap
    comp = load_component_data()
    feat_df, feature_cols, _ = engineer_features(comp)
    model, label_enc, _ = train_classifier(feat_df, feature_cols)
    X = feat_df[feature_cols].values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)   # list/array per class
    return feat_df, feature_cols, model, label_enc, shap_values


def explain_classification(part_no, k=3):
    """Return the top-`k` features driving `part_no`'s predicted class,
    as [{feature, shap_value, direction}], most influential first."""
    feat_df, feature_cols, model, label_enc, shap_values = _rf_explainer()
    idx = feat_df.index[feat_df['part_no'] == part_no]
    if len(idx) == 0:
        return []
    row = feat_df.loc[idx[0]]
    X = row[feature_cols].values.reshape(1, -1)
    pred_class = int(model.predict(X)[0])

    # shap_values shape handling across shap versions:
    # (n_classes, n_samples, n_features) or list of (n_samples, n_features)
    sv = np.asarray(shap_values)
    if sv.ndim == 3 and sv.shape[0] == len(label_enc.classes_):
        contrib = sv[pred_class, idx[0]]
    elif sv.ndim == 3:                      # (n_samples, n_features, n_classes)
        contrib = sv[idx[0], :, pred_class]
    else:
        contrib = sv[idx[0]]

    order = np.argsort(-np.abs(contrib))[:k]
    out = []
    for j in order:
        out.append({
            'feature': _FEATURE_LABELS.get(feature_cols[j], feature_cols[j]),
            'shap_value': round(float(contrib[j]), 4),
            'direction': 'increases' if contrib[j] >= 0 else 'decreases',
        })
    return out


def explain_risk(part_no, supplier_id, component_class, k=3):
    """Top-`k` signals driving a part/supplier's risk score — read straight
    from the transparent composite's breakdown (no approximation needed)."""
    from modules.module4_risk import build_supplier_features, compute_risk_signals
    _, _, breakdown = compute_risk_signals(
        part_no, supplier_id, component_class, build_supplier_features())
    ranked = sorted(breakdown.items(), key=lambda kv: -kv[1]['points'])[:k]
    return [{'signal': name, 'risk': b['risk'], 'points': b['points']}
            for name, b in ranked]
