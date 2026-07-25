from modules.explain import explain_classification, explain_risk


def test_classification_reasons_shape():
    reasons = explain_classification("IGBT-G4PC50W", k=3)
    assert 1 <= len(reasons) <= 3
    for r in reasons:
        assert "feature" in r and "shap_value" in r
        assert r["direction"] in ("increases", "decreases")


def test_unknown_part_returns_empty():
    assert explain_classification("NOPE-XYZ") == []


def test_risk_explanation_reads_breakdown():
    out = explain_risk("ASM-INV-1KW", 5, "Custom", k=3)
    assert len(out) == 3
    # single_source should be the top contributor for a single-sourced part
    assert out[0]["signal"] == "single_source"
    assert out[0]["points"] >= out[1]["points"]
