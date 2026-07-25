# CHANGES — AgentProcure engineering pass

Summary of the corrections applied per the engineering handoff. Every commit
kept the Streamlit app booting and `evaluate.py` green. Commits are prefixed
`[stage0]` / `[1.x]`, one task per commit (exceptions noted).

## Stage 0 — get it running (foundation)

The repo could **not** build its own database from a clean checkout:
`database/schema.sql` (referenced by `db_connect.py`) was never committed, and
`synthetic_data/generate_data.py` only ran `INSERT`s. The local Postgres was
also unreachable (empty `.env`, password-protected).

- Reconstructed `database/schema.sql` (6 tables) from the generator's INSERTs
  and the module/app queries.
- Added a **dual-backend `db_connect.py`**: same public API, defaults to a
  server-less **SQLite fixture** (`data/agentprocure.db`, gitignored,
  regenerate via `generate_data.py`). A small `_translate_sql()` maps the
  project's Postgres-isms to SQLite (`STDDEV` aggregate, date subtraction →
  `julianday`, `EXTRACT`/`DATE_TRUNC` → `strftime`, `SERIAL`, `%s`→`?`) and
  registers date adapters dropped in Python 3.12+.

Result: `generate_data.py` populates 45 components / 18 suppliers / 135 AVL /
700 POs; all five modules, the full pipeline, and the app run with no server.

## Part 1 corrections

| Task | File(s) | What changed | Before → After |
|---|---|---|---|
| **1.1** CV / out-of-sample | `modules/evaluation.py` (new), `module1`, `module4`, `evaluate.py` | Split `train_*` (deployed, all data) from `evaluate_*_cv` (out-of-sample via `cross_val_predict`; adaptive `StratifiedKFold`/`LeaveOneOut`); confusion-matrix PNGs; `RANDOM_SEED=42` threaded. | SVM **100% in-sample → 61.7% ± 24.5% CV** |
| **1.2** imbalance metrics | `evaluation.py`, `module4` | balanced accuracy, macro-F1, weighted-F1; SVM `class_weight='balanced'`. | accuracy-only → +balanced 57.6% / macro-F1 0.564 |
| **1.3** naive baselines + lift | `evaluation.py` | `DummyClassifier` majority/stratified, CV'd identically; lift reported. | no baseline → RF lift **+0.444**, SVM lift **+0.205** |
| **1.4** ARIMA | `module3_cost.py`, `app.py`(now `dashboard.py`), `evaluate.py` | Naive persistence baseline + **MASE**; AIC order logging; ADF test for `d`; **95% prediction band** on the cost chart; series config dict. | MAPE-only → +MASE (copper 6.23 vs 6.28; alum 2.52 vs 2.41), orders `(1,1,0)`/`(0,1,1)`, ADF p≈0.57 |
| **1.5** RL claim | `rl_weight_optimizer.py`, README | Documented the ε-greedy bandit (action space / reward / algorithm); added a seeded regret + cumulative-reward curve (`results/rl_learning_curve.png`). | asserted "RL" → demonstrable bandit; standalone (not in live path) stated |
| **1.6** synthetic caveats | README, `metrics_summary.md` | "Data & Evaluation Caveats" section: component_class is a hardcoded column, risk label is a rule-based composite, prices/PO simulated. | silent → explicit |
| **1.7** reproducible eval | `evaluate.py` (new), `Makefile` | Single seeded entry point regenerating `results/metrics_summary.md`; byte-identical across runs. | screenshots → `make eval` |
| **1.8** tests | `tests/`, `modules/bom.py` (new) | 16 pytest tests (BOM parsing, hand-computed TOPSIS, cost-forecast CI, optimizer constraints/rebalance, baselines) — **no live DB**. | none → 16 passing |
| **1.9** CI | `.github/workflows/ci.yml`, `ruff.toml` | Python 3.13, install, `ruff check`, `pytest` on push/PR; real CI badge. | static "active" badge → real CI |
| **1.10** secrets | `.env.example` (new), `.gitignore`, `auth_config.yaml`, `app_auth.py` | `.env.example` template; auth marked DEMO-ONLY; cookie key honors `AUTH_COOKIE_KEY`. | — |
| **1.11** deps + README | `requirements.txt`, README | Pinned `matplotlib`/`pytest`/`ruff`; reconciled every README number to `evaluate.py`. | 54/405/2100 counts, 93%/95.9% → real 18/135/700, CV figures |
| **1.12** Claude/AI claims | README, `dashboard.py`, `requirements.txt` | Claude is **not** called anywhere; relabeled as *planned*, added a Roadmap; `anthropic` marked RESERVED. | overclaimed → honest |
| **1.13** dashboard dedup | `dashboard.py` (new), `app.py`, `app_auth.py` | One shared `render(role, configure, auth_user)`; thin entry points; deleted a broken nested duplicate. | 2–3 diverging copies → 1 |

## Git-history secret scan (Task 1.10)

**CLEAN.** `git log -p` grep for `sk-ant-*`, `AKIA*`, and plaintext
`password/secret` matches found nothing. Working tree has no literal secrets;
all keys are read via `os.getenv` (`db_connect`, `fetch_fred`).
`auth_config.yaml` holds only bcrypt demo hashes + a placeholder cookie key.
**No rotation or history rewrite needed.**

## Final consolidated metrics (from `python evaluate.py`, seed 42)

| Model / metric | Value | Baseline | Lift |
|---|---|---|---|
| RF classification — CV accuracy | 100% ± 0% | majority 55.6% | +0.444 |
| RF — balanced acc / macro-F1 | 100% / 1.00 | — | — |
| SVM risk — CV accuracy | 61.7% ± 24.5% | majority 41.2% | +0.205 |
| SVM — balanced acc / macro-F1 | 57.6% / 0.564 | — | — |
| ARIMA MAPE (copper / aluminum) | 13.74% / 7.00% | — | — |
| ARIMA MASE vs naive (copper / aluminum) | 6.23 / 2.52 | naive 6.28 / 2.41 | copper wins, aluminum loses |
| Cost savings vs worst-case qualified supplier | $1,403.92 (8.17%) | — | — |
| Avg risk score (balanced) | 44.4 / 100 | — | — |

RF's 100% reflects a near-deterministic synthetic label (rule recovery); the
SVM's honest ~62% is the headline correction. See `results/metrics_summary.md`
(auto-generated) and the confusion-matrix / learning-curve PNGs in `results/`.

## Part 2 (scope expansion) — all stages complete

| Stage | What shipped |
|---|---|
| **2.1** Typed tools | `agent/tools.py` — five modules as pure functions with pydantic returns, Anthropic tool specs, and a `run_tool()` dispatcher (JSON round-trips). |
| **2.2** Real risk signals | `compute_risk_signals()` — transparent 0–100 composite of real PO-history signals (single-source HHI, OTIF, lead-time variance, price volatility, country risk, quality) with documented weights; replaces the synthetic SVM label as the score driver. Single-sourced parts now correctly rank highest. |
| **2.3** Explainability | `modules/explain.py` — SHAP (TreeExplainer) top-3 drivers for the RF classifier, surfaced on the dashboard; risk uses its own transparent breakdown. |
| **2.4** MILP optimizer | `optimize_milp()` / `pareto_frontier()` (PuLP/CBC) — one-supplier-per-part + concentration cap; real cost-vs-risk **Pareto frontier** (`results/pareto_frontier.png`) replacing the greedy scenarios that collapsed to one plan. |
| **2.5** Agent orchestrator ⭐ | `agent/orchestrator.py` — Claude Messages API tool-use loop with a max-turns guard and a grounding post-check that flags any $/% figure not traced to a tool result. Dashboard "Ask AgentProcure" page. Runs live with `ANTHROPIC_API_KEY`; loop unit-tested with a mock. |
| **2.6** What-if | `modules/whatif.py` — suspend-supplier / commodity-shock / demand-surge scenarios re-run the MILP and show cost/risk deltas + re-sourced lines. Dashboard "What-If" page. |
| **2.7** Public demo | Self-seeding SQLite fixture + `DEMO_MODE` read-only flag; deploy-ready for Streamlit Community Cloud (one-click, needs maintainer's account). |

New result artifacts (regenerated by `evaluate.py` / module self-tests):
`results/rf_confusion_matrix.png`, `svm_confusion_matrix.png`,
`rl_learning_curve.png`, `pareto_frontier.png`. Test count grew from 16 → 42
(added tools, risk-signals, MILP, what-if, explain, and orchestrator suites),
all DB-free / no API key required. New deps: `PuLP`, `shap` (pinned).

**Note:** the Stage 2.2 change makes the risk *score* signal-driven, so the
avg-risk figure in the metrics table above shifted (44.4 with the old
factor-based score; the signal composite is now the pipeline default).

## Where the code differed from the handoff (and how I adapted)

- **Missing `schema.sql`** (not mentioned in the handoff) — reconstructed it;
  this was the actual blocker to reproducibility.
- **Dataset size**: handoff/README said 54 suppliers / 405 AVL / 2,100 POs; the
  generator actually makes **18 / 135 / 700**. Reconciled everything to reality.
- **RF was already single-split (not in-sample)**; the in-sample problem was the
  **SVM** (100% here, not the README's 95.9% — a stale run). CV applied to both.
- **Claude API is entirely unused** (not "cosmetic") — relabeled as planned.
- **Data layer** = SQLite fixture (user's choice) rather than live Postgres, so
  eval/tests/CI/demo need no server. The Postgres path is retained.
- **A third, broken dashboard copy** existed at `streamlit_app/streamlit_app/…`;
  deleted during 1.13.
- **1.1–1.3 committed together** (shared evaluation module; splitting would have
  produced broken intermediate commits) — noted in that commit.
