import numpy as np

from modules.evaluation import (
    evaluate_baselines, evaluate_classifier, make_cv, lift_over_majority,
)
from sklearn.tree import DecisionTreeClassifier


def _data():
    rng = np.random.RandomState(0)
    # Imbalanced, but linearly separable-ish 3-class toy set.
    X = np.vstack([rng.normal(0, 1, (30, 2)),
                   rng.normal(4, 1, (12, 2)),
                   rng.normal(8, 1, (9, 2))])
    y = np.array([0] * 30 + [1] * 12 + [2] * 9)
    return X, y


def test_baselines_return_sane_ranges():
    X, y = _data()
    base = evaluate_baselines(X, y)
    assert set(base) == {"majority_class", "stratified"}
    for stats in base.values():
        for v in stats.values():
            assert 0.0 <= v <= 1.0
    # Majority baseline accuracy ~ the majority-class prevalence (30/51).
    assert abs(base["majority_class"]["accuracy"] - 30 / 51) < 0.05


def test_real_model_beats_majority_baseline():
    X, y = _data()
    ev = evaluate_classifier(DecisionTreeClassifier(random_state=0), X, y)
    base = evaluate_baselines(X, y)
    lift = lift_over_majority(ev["accuracy_mean"], base)
    assert lift > 0                       # separable data -> positive lift
    assert 0.0 <= ev["balanced_accuracy"] <= 1.0
    assert "confusion_matrix" in ev


def test_make_cv_adapts_to_small_classes():
    from sklearn.model_selection import LeaveOneOut
    _, name = make_cv(np.array([0, 0, 1, 1, 1]))
    assert "StratifiedKFold" in name
    # A singleton class forces LeaveOneOut.
    cv, name = make_cv(np.array([0, 1, 1, 1, 1]))
    assert isinstance(cv, LeaveOneOut)
