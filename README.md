# Illiquid bond valuation (Yubi Challenge, Problem 2)

Inference engine for non-actively-traded Indian corporate bonds: point yield/price
plus calibrated uncertainty intervals, built for as-of evaluation with no look-ahead.

## Quick start

```text
make setup          # .venv from requirements-dev.lock (exact pins + hashes)
make run            # Docker: load sample → fit → value batch → summary (offline)
make app            # Streamlit desk on data/sample (localhost:8501)
make test           # pytest (includes invariant summary)
make bench          # SYNTHETIC benches + quotes committed REAL-DATA
make lint           # ruff + mypy
```

**Live desk:** https://yubi-illiquid-desk.onrender.com (runs on the committed five-day NSDL sample; it makes no live NSDL calls).

The free-tier Render service may take about a minute to wake on first load after idle. The Model Health page runs a synthetic stress suite on first open and can take a few minutes on the free tier; it is cached afterwards.

Requires GNU Make, Python 3.11, and Docker for `make run`.

**Measured `make run` wall clock** (12th Gen Intel Core i5-1235U, Docker Desktop,
warm image layers, container `--network none`): **8.1 s**. Demo internals inside the
container ≈ 4.9 s (load 0.7 s + fit 2.1 s + stratified value 0.9 s). Budget: under 3
minutes on a laptop with no network during the container run. The one-off `docker build`
needs network once (it pulls the digest-pinned base image and installs hash-locked wheels);
`docker run` itself uses `--network none`.

The full test suite (`make test`) takes about **4 minutes** on an idle laptop (250 s
measured; up to about 7 minutes when other jobs are running); `make run` takes seconds.

## Architecture

```mermaid
flowchart LR
  raw[NSDL daily XLS] --> load[data.loader]
  load --> trades[trades / bond_master]
  trades --> feats[features.panel as-of]
  feats --> gbm[models.gbm residual GBM]
  gbm --> conf[uncertainty Mondrian / ACI]
  conf --> eng[engine.ValuationEngine]
  eng --> out[yield + price + interval + status]
  syn[synthetic truth] -.-> bench[bench / stress]
  eng -.-> bench
```

## Repo map

```text
src/yubi_valuation/
  data/         NSDL load, validation, sample slice
  pricing/      bond maths (day count, YTM, DV01) — NumPy only
  features/     as-of panel (peers, market factor, liquidity, frequency)
  models/       B1/B2/B3 baselines + anchored residual LightGBM
  uncertainty/  Mondrian / ACI / rolling conformal + Wilson helpers
  engine/       public value / value_batch API
  eval/         reconcile, abstention, walk-forward reports
  synthetic/    Nelson–Siegel ground truth + stress suite
  bench/        make bench / make real-data
  app/          Streamlit desk + make run demo
  cli.py        entry point
tests/          mirrors packages + repo-contract pin tests
data/sample/    committed 5-day slice for make run / make app
data/raw/       full NSDL extract (git-ignored)
reports/        benchmarks, real_data/, model reports
Dockerfile      digest-pinned CLI demo image
Dockerfile.app  Streamlit desk image (Render / HF)
render.yaml     Render Blueprint for the desk
```

## Commands

| Command | What it does |
| --- | --- |
| `make setup` | Create `.venv` from `requirements-dev.lock` (`--require-hashes`) |
| `make lint` / `make test` | Ruff + mypy; pytest with invariant summary |
| `make run` | `docker build` then `docker run --network none` → stratified sample demo (`python -m yubi_valuation run`) |
| `make bench` | SYNTHETIC latency/throughput/stress/scale → `reports/benchmarks.md` |
| `make real-data` | Stamp `reports/real_data/` from full NSDL (no-op if `data/raw` absent) |
| `make app` | Streamlit desk on `data/sample` (no NSDL) |
| `make lock` | Regenerate both lockfiles from `pyproject.toml` |

Local demo without Docker (after `make setup`):

```text
python -m yubi_valuation run --data data/sample --out data/processed/sample
```

## Data sources and limits

- **Primary:** NSDL Trade Repository daily `.xls` reports (secondary trades + primary
  issuance), **21 Oct 2026 – 4 Dec 2026** (~31 files, ~4,088 traded bonds). Not shipped
  in git — place files in `data/raw/` (see challenge organisers / NSDL portal).
- **Sample:** `data/sample/` is a real five-day slice of the public NSDL reports (the last five report dates), committed so `make run` and `make app` work offline and reviewers can reproduce the demo.
- **Limits:** short history (~31 trading days); ~half of bonds lack a rating; OTC yields are
  noisy; many bonds trade on only 1–2 days; capital-market rows are not the OTC evaluation
  target. REAL-DATA metrics live in `reports/real_data/` and are quoted by `make bench`,
  never recomputed from the sample.

## Assumptions

- Valuation at date \(t\) uses only information strictly before \(t\) (no look-ahead).
- Coupon frequency is inferred as-of; missing history widens uncertainty.
- Segment (`capital_market` / `otc`) and yield tier are model features; metrics are
  reported per segment and on reconciled + all-supported scopes.
- Missing rating is an explicit category plus a market-implied credit tier — never a
  silently imputed notch.
- Abstention is a headline: unsupported instruments are not scored as errors.
- Seeds are fixed (`42` unless overridden); builds use hash-pinned wheels only.

## Reproducibility

- Every direct dependency in `pyproject.toml` is pinned with `==`.
- `requirements.lock` / `requirements-dev.lock` pin the full transitive closure with
  SHA-256 hashes. `tests/test_repo_contract.py` fails if any pin is not exact `==`.
- Docker base image is pinned by digest; installs use `--require-hashes --only-binary :all:`;
  process runs as non-root `appuser`.
- `PYTHONHASHSEED=0` in the image for deterministic hashing.
- System package `libgomp1` (needed by LightGBM) is installed **without** a Debian
  patch-version pin. Exact `libgomp1=…` revisions disappear from mirrors and break
  rebuilds; the digest-pinned base image plus hash-locked wheels are the reproducibility
  contract that matters.

## Trade-offs (what I prioritised / one more week)

**Prioritised:** as-of correctness and invariants; a small public engine API; honest
calibration reporting (REAL-DATA vs SYNTHETIC separated; no tiny-sample headlines);
offline `make run` under three minutes; reproducible locks and Docker.

**With one more week:** a daily feature store so single-ISIN latency skips peer scans;
tighter cold-start calibration (hold out bonds from training when fitting intervals);
richer stress at full NSDL scale in CI; packaging the REAL-DATA model fit so reviewers
need not re-run the multi-minute design search; and a faster single-ISIN peer index.

## Submission

`SUBMISSION.md` is the eight-section write-up (≤800 words). AI mistakes found while
building are logged in `docs/ai_audit_notes.md`. `.cursor/rules/` holds the project brief
given to the Cursor agent.