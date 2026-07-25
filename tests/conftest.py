import os
import sys

# Repo root on path; server-less SQLite backend for any DB-touching test.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DB_BACKEND", "sqlite")
