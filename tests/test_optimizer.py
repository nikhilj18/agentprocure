from modules.module5_optimizer import (
    check_constraints, rebalance, CONCENTRATION_CAP,
)


def _rec(part, sup, region, value, qty, landed, **kw):
    base = dict(
        part_no=part, recommended_supplier=sup, supplier_region=region,
        line_value=value, quantity_required=qty, landed_cost=landed,
        component_class="Commodity", risk_flags=[], topsis_score=0.7,
        risk_score=40, swap_log=[], score_gap=0.05,
        backup_supplier=None, backup_supplier_id=None,
        backup_landed_cost=landed, backup_topsis=0.6, backup_risk_score=45,
    )
    base.update(kw)
    return base


def test_concentration_violation_detected_and_fixed():
    # One supplier holds 100% of value -> over the 30% cap.
    recs = [
        _rec("P1", "Mega", "Asia", 80, 10, 8.0,
             backup_supplier="Alt", backup_supplier_id=2,
             backup_landed_cost=9.0),
        _rec("P2", "Mega", "Asia", 20, 10, 2.0),   # no backup
    ]
    violations = check_constraints(recs)
    assert any(v["type"] == "concentration" for v in violations)

    fixed, swap_log = rebalance(recs, violations)
    assert len(swap_log) == 1                       # the line with a backup swapped
    # Mega no longer over the cap after the swap.
    total = sum(r["line_value"] for r in fixed)
    mega = sum(r["line_value"] for r in fixed if r["recommended_supplier"] == "Mega")
    assert mega / total <= CONCENTRATION_CAP


def test_dominant_supplier_is_selected():
    # A strictly cheaper, higher-score supplier should be the one kept:
    # after rebalancing away from the over-concentrated 'Mega', the
    # dominant backup 'Alt' carries the swapped line.
    recs = [
        _rec("P1", "Mega", "Asia", 90, 10, 9.0,
             backup_supplier="Alt", backup_supplier_id=2,
             backup_landed_cost=5.0),           # Alt strictly cheaper
        _rec("P2", "Alt", "Europe", 5, 1, 5.0),
    ]
    fixed, swap_log = rebalance(recs, check_constraints(recs))
    p1 = next(r for r in fixed if r["part_no"] == "P1")
    assert p1["recommended_supplier"] == "Alt"


def test_constraint_respected_when_no_backup_available():
    # Over-concentrated supplier with NO qualified backup (e.g. the only
    # alternative is suspended) must not be swapped away arbitrarily.
    recs = [
        _rec("P1", "Mega", "Asia", 100, 10, 10.0),   # no backup
        _rec("P2", "Alt", "Europe", 10, 1, 10.0),
    ]
    violations = check_constraints(recs)
    assert any(v["type"] == "concentration" for v in violations)
    fixed, swap_log = rebalance(recs, violations)
    assert swap_log == []
    assert next(r for r in fixed if r["part_no"] == "P1")["recommended_supplier"] == "Mega"
