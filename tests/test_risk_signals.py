from modules.module4_risk import (
    build_supplier_features, compute_risk_signals, part_supplier_hhi,
    RISK_WEIGHTS, COUNTRY_RISK,
)


def test_risk_weights_sum_to_one():
    assert abs(sum(RISK_WEIGHTS.values()) - 1.0) < 1e-9


def test_hhi_single_source_is_one():
    # ASM-INV-1KW is qualified to a single supplier in the fixture.
    assert part_supplier_hhi("ASM-INV-1KW") == 1.0
    # A multi-sourced commodity part is less concentrated.
    assert part_supplier_hhi("RES-0402-10K") < 1.0


def test_risk_score_in_range_and_signal_driven():
    f = build_supplier_features()
    sid = int(f["supplier_id"].iloc[0])
    score, flags, breakdown = compute_risk_signals(
        "RES-0402-10K", sid, "Commodity", f)
    assert 0 <= score <= 100
    assert set(breakdown) == set(RISK_WEIGHTS)
    for b in breakdown.values():
        assert 0.0 <= b["risk"] <= 1.0
        assert b["points"] >= 0.0
    assert flags   # at least one human-readable factor


def test_single_source_critical_scores_higher_than_multisource_commodity():
    f = build_supplier_features()
    sid = int(f["supplier_id"].iloc[0])
    single, _, _ = compute_risk_signals("ASM-INV-1KW", 5, "Custom", f)
    multi, _, _ = compute_risk_signals("RES-0402-10K", sid, "Commodity", f)
    assert single > multi


def test_country_risk_ordering():
    assert COUNTRY_RISK["USA"] < COUNTRY_RISK["China"]
