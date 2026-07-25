import os
import sys

import pytest

# Repo root on path; server-less SQLite backend for any DB-touching test.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DB_BACKEND", "sqlite")


@pytest.fixture(scope="session", autouse=True)
def _ensure_db():
    """Populate the SQLite fixture once per test session if it's empty
    (seeded, so it's deterministic). Keeps DB-touching tests self-contained
    without requiring a live server."""
    from database.db_connect import run_query
    try:
        n = int(run_query("SELECT COUNT(*) AS n FROM component_master")["n"].iloc[0])
    except Exception:
        n = 0
    if n == 0:
        from synthetic_data import generate_data as gd
        parts = gd.generate_components()
        sup = gd.generate_suppliers()
        gd.generate_avl(parts, sup)
        gd.generate_po_history(parts, sup)
    yield
