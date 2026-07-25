# modules/bom.py
# ─────────────────────────────────────────────────────────────
# Bill-of-Materials parsing + validation, factored out so the
# dashboards and tests share one implementation (Tasks 1.8 / 1.13).
# ─────────────────────────────────────────────────────────────

import pandas as pd

REQUIRED_COLUMNS = {"part_no", "quantity_required"}


class BOMValidationError(ValueError):
    """Raised when an uploaded BOM is malformed."""


def validate_bom_df(df):
    """Validate and normalize a BOM DataFrame.

    Ensures the required columns are present, drops blank part numbers,
    and coerces quantity_required to a positive integer. Raises
    BOMValidationError with a clear message on any problem.
    """
    if df is None or len(df.columns) == 0:
        raise BOMValidationError("BOM is empty or unreadable.")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise BOMValidationError(
            f"BOM is missing required column(s): {', '.join(sorted(missing))}. "
            f"Expected at least: {', '.join(sorted(REQUIRED_COLUMNS))}."
        )

    out = df.copy()
    out["part_no"] = out["part_no"].astype(str).str.strip()
    out = out[out["part_no"] != ""]
    if out.empty:
        raise BOMValidationError("BOM contains no valid part numbers.")

    qty = pd.to_numeric(out["quantity_required"], errors="coerce")
    if qty.isna().any():
        bad = out.loc[qty.isna(), "part_no"].tolist()
        raise BOMValidationError(
            f"Non-numeric quantity_required for: {', '.join(map(str, bad[:5]))}."
        )
    if (qty <= 0).any():
        raise BOMValidationError("quantity_required must be a positive number.")
    out["quantity_required"] = qty.astype(int)
    return out.reset_index(drop=True)


def parse_bom(source):
    """Read a BOM from a path or file-like object and validate it."""
    try:
        df = pd.read_csv(source)
    except Exception as e:
        raise BOMValidationError(f"Could not read BOM CSV: {e}") from e
    return validate_bom_df(df)
