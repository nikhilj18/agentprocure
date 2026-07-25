# database/db_connect.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: One place to handle all database access. Every other
# module imports from here — they never write their own connection
# code (DRY principle).
#
# BACKENDS
# --------
# Two interchangeable backends are supported so the project runs
# with or without a live PostgreSQL server:
#
#   * postgres — the production backend (psycopg2), used when
#                DB_BACKEND=postgres or DB_HOST is set in .env.
#   * sqlite   — a server-less, file-based fixture (default when no
#                DB_HOST is configured). The synthetic data is
#                generated into a single .db file, so evaluation,
#                tests, CI, and the public demo need no live server.
#
# The public API (get_connection / run_query / run_insert /
# run_insert_many / table_exists) is identical for both backends.
# Postgres-flavoured SQL in the modules is translated on the fly
# for SQLite (see _translate_sql), so callers stay backend-agnostic.
# ─────────────────────────────────────────────────────────────

import os
import re
import sqlite3
import pandas as pd
from datetime import date, datetime
from dotenv import load_dotenv

load_dotenv()

# ── Backend selection ────────────────────────────────────────
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_SQLITE_PATH = os.path.join(_REPO_ROOT, "data", "agentprocure.db")
_SCHEMA_PATH = os.path.join(_REPO_ROOT, "database", "schema.sql")


def get_backend():
    """Return 'postgres' or 'sqlite'.

    Explicit DB_BACKEND wins; otherwise we infer sqlite when no
    DB_HOST is configured (the common local / CI / demo case).
    """
    explicit = os.getenv("DB_BACKEND", "").strip().lower()
    if explicit in ("postgres", "postgresql", "pg"):
        return "postgres"
    if explicit in ("sqlite", "sqlite3"):
        return "sqlite"
    return "postgres" if os.getenv("DB_HOST", "").strip() else "sqlite"


def _sqlite_path():
    return os.getenv("SQLITE_PATH", "").strip() or _DEFAULT_SQLITE_PATH


# ── SQLite dialect adaptation ────────────────────────────────
# Python 3.12+ dropped the default date/datetime adapters, so we
# register explicit ISO-string adapters. Stored as 'YYYY-MM-DD'
# TEXT, which keeps strftime()/julianday() working in queries.
sqlite3.register_adapter(date, lambda d: d.isoformat())
sqlite3.register_adapter(datetime, lambda d: d.isoformat(sep=" "))


class _SampleStdDev:
    """Sample standard deviation (ddof=1) aggregate.

    Mirrors PostgreSQL STDDEV(): returns NULL for < 2 values.
    """

    def __init__(self):
        self._vals = []

    def step(self, value):
        if value is not None:
            self._vals.append(float(value))

    def finalize(self):
        n = len(self._vals)
        if n < 2:
            return None
        mean = sum(self._vals) / n
        var = sum((v - mean) ** 2 for v in self._vals) / (n - 1)
        return var ** 0.5


_DATEDIFF_RE = re.compile(
    r"(\w+\.)?actual_delivery_date\s*-\s*(\w+\.)?po_date", re.IGNORECASE
)
_EXTRACT_MONTH_RE = re.compile(
    r"EXTRACT\s*\(\s*MONTH\s+FROM\s+([\w.]+)\s*\)", re.IGNORECASE
)
_DATE_TRUNC_MONTH_RE = re.compile(
    r"DATE_TRUNC\s*\(\s*'month'\s*,\s*([\w.]+)\s*\)", re.IGNORECASE
)


def _translate_sql(sql):
    """Translate the small set of Postgres-isms used in this project
    into their SQLite equivalents. Safe to call on already-portable
    SQL (the patterns simply won't match)."""
    # date - date  ->  fractional days via julianday()
    sql = _DATEDIFF_RE.sub(
        lambda m: (f"(julianday({m.group(1) or ''}actual_delivery_date) - "
                   f"julianday({m.group(2) or ''}po_date))"),
        sql,
    )
    # EXTRACT(MONTH FROM col)  ->  integer month
    sql = _EXTRACT_MONTH_RE.sub(
        lambda m: f"CAST(strftime('%m', {m.group(1)}) AS INTEGER)", sql
    )
    # DATE_TRUNC('month', col)  ->  'YYYY-MM-01' string
    sql = _DATE_TRUNC_MONTH_RE.sub(
        lambda m: f"strftime('%Y-%m-01', {m.group(1)})", sql
    )
    # DDL: SERIAL PRIMARY KEY -> INTEGER PRIMARY KEY (auto-increments in SQLite)
    sql = re.sub(r"\bSERIAL\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY",
                 sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bSERIAL\b", "INTEGER", sql, flags=re.IGNORECASE)
    # psycopg2 %s placeholders -> sqlite ? (strftime formats use %m/%Y, never %s)
    sql = sql.replace("%s", "?")
    return sql


_SQLITE_INITIALIZED = False


def _init_sqlite_schema(conn):
    """Create all tables from schema.sql if they don't exist yet."""
    global _SQLITE_INITIALIZED
    if _SQLITE_INITIALIZED:
        return
    if os.path.exists(_SCHEMA_PATH):
        with open(_SCHEMA_PATH) as f:
            ddl = f.read()
        for stmt in ddl.split(";"):
            if stmt.strip():
                conn.execute(_translate_sql(stmt))
        conn.commit()
    _SQLITE_INITIALIZED = True


def _sqlite_connect():
    os.makedirs(os.path.dirname(_sqlite_path()), exist_ok=True)
    conn = sqlite3.connect(_sqlite_path())
    conn.execute("PRAGMA foreign_keys = ON")
    conn.create_aggregate("stddev", 1, _SampleStdDev)
    _init_sqlite_schema(conn)
    return conn


# ── Public API ───────────────────────────────────────────────
def get_connection():
    """Return a live DB connection for the active backend."""
    if get_backend() == "postgres":
        import psycopg2
        return psycopg2.connect(
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT"),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
        )
    return _sqlite_connect()


def _prepare(sql):
    """Backend-appropriate SQL text."""
    return sql if get_backend() == "postgres" else _translate_sql(sql)


def run_query(sql, params=None):
    """Run a SELECT and return a pandas DataFrame.

    Always use params (tuple) rather than string-formatting values,
    to prevent SQL injection.
    """
    conn = get_connection()
    try:
        df = pd.read_sql(_prepare(sql), conn, params=params)
    finally:
        conn.close()
    return df


def run_insert(sql, params):
    """Run a single INSERT / UPDATE / DELETE. Commits on success,
    rolls back on error."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(_prepare(sql), params)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def run_insert_many(sql, params_list):
    """Insert many rows in one call (much faster than a loop)."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.executemany(_prepare(sql), params_list)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def table_exists(table_name):
    """Return True if a table with the given name exists."""
    if get_backend() == "postgres":
        df = run_query(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema='public' AND table_name=%s",
            params=(table_name,),
        )
    else:
        df = run_query(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            params=(table_name,),
        )
    return len(df) > 0


# ── SELF-TEST ────────────────────────────────────────────────
# Run directly to test: python database/db_connect.py
if __name__ == "__main__":
    print(f"\n🔍 Testing database connection (backend: {get_backend()})...")
    print("=" * 50)
    try:
        if get_backend() == "postgres":
            df = run_query(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
            tables = list(df["table_name"])
        else:
            df = run_query(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "ORDER BY name"
            )
            tables = list(df["name"])

        if not tables:
            print("⚠️  Connected but no tables found.")
            print("    Run: python synthetic_data/generate_data.py")
        else:
            loc = (f"{os.getenv('DB_NAME')} on {os.getenv('DB_HOST')}"
                   if get_backend() == "postgres" else _sqlite_path())
            print(f"✅ Connected to {loc}")
            print(f"\n📋 Tables ({len(tables)} found):")
            for t in tables:
                print(f"   ✔ {t}")
            expected = {
                "component_master", "supplier_master",
                "approved_vendor_list", "po_history",
                "bom_input", "sourcing_recommendations",
            }
            missing = expected - set(tables)
            if missing:
                print(f"\n⚠️  Missing tables: {missing}")
            else:
                print("\n🎉 All 6 required tables are present.")
    except Exception as e:
        print(f"\n❌ Connection failed!\n   Error: {e}")
