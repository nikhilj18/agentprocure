import io
import os

import pytest

from modules.bom import parse_bom, validate_bom_df, BOMValidationError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sample_bom_parses_to_expected_shape():
    df = parse_bom(os.path.join(REPO, "sample_bom.csv"))
    assert {"part_no", "quantity_required"}.issubset(df.columns)
    assert len(df) > 0
    # quantity coerced to positive int
    assert str(df["quantity_required"].dtype).startswith("int")
    assert (df["quantity_required"] > 0).all()


def test_missing_required_column_raises_clear_error():
    bad = io.StringIO("part_no,qty\nRES-0402-10K,100\n")
    with pytest.raises(BOMValidationError) as exc:
        parse_bom(bad)
    assert "quantity_required" in str(exc.value)


def test_non_numeric_quantity_raises():
    bad = io.StringIO("part_no,quantity_required\nRES-0402-10K,lots\n")
    with pytest.raises(BOMValidationError):
        parse_bom(bad)


def test_blank_part_numbers_dropped():
    import pandas as pd
    df = pd.DataFrame({"part_no": ["RES-0402-10K", "  "],
                       "quantity_required": [100, 5]})
    out = validate_bom_df(df)
    assert len(out) == 1
    assert out.iloc[0]["part_no"] == "RES-0402-10K"
