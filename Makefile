# AgentProcure — developer tasks
# Defaults to the server-less SQLite fixture (no live Postgres needed).

.PHONY: data eval test lint

# Populate the SQLite fixture (seeded, reproducible).
data:
	DB_BACKEND=sqlite python synthetic_data/generate_data.py

# Reproducible, seeded evaluation — regenerates results/metrics_summary.md.
eval:
	DB_BACKEND=sqlite python evaluate.py

# Unit tests (no live DB required).
test:
	DB_BACKEND=sqlite pytest -q

# Lint (added in Task 1.9).
lint:
	ruff check . || true
