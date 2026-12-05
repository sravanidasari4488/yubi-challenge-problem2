# yubi-challenge-problem2-illiquid-valuation

Yubi Engineering Campus Challenge, Problem 2: an inference engine that prices
non-actively-traded Indian corporate bonds and reports a point estimate together
with calibrated confidence metrics.

**Status: skeleton.** Layout, tooling and CI are in place. There is no pricing or
modelling logic yet, so `make run`, `make bench` and `make app` exit non-zero
with a "not implemented" message.

## Quick start

Requires GNU Make, Python 3.11 and Docker.

| Command      | What it does                                                                |
| ------------ | --------------------------------------------------------------------------- |
| `make setup` | Creates `.venv` from `requirements-dev.lock` (exact versions, hash-checked) |
| `make lint`  | `ruff check`, `ruff format --check`, `mypy --strict`                        |
| `make test`  | `pytest`                                                                    |
| `make run`   | Builds the Docker image, then runs it on `data/sample/` with `--network none` |
| `make bench` | Stress-workload benchmark                                                   |
| `make app`   | Launches the app                                                            |
| `make lock`  | Regenerates both lock files from `pyproject.toml`                           |

## CLI

Run inside the virtual environment, as `python -m yubi_valuation <command>`.

| Command | What it does |
| ------- | ------------ |
| `load --raw data/raw --out data/processed [--report docs/data_quality.md]` | Parses the NSDL reports into `trades.csv`, `bond_master.csv`, an exclusion log and `manifest.json` (SHA-256). `--report` also writes the data-quality report. |
| `run [--data data/sample] [--out data/processed/sample]` | Runs the data stage on the sample and prints a summary. Pricing, yield curve and calibration are not implemented yet and the command says so. Exit code 2 on a load error. |
| `bench`, `app` | Not implemented yet. Exit code 1. |

Reconcile prices with reported yields (needs `data/processed` from `load`; about 40 s). It writes `docs/pricing_reconciliation.md` and, in `data/processed`, `yield_targets.csv`, `yield_reconciliation_bonds.csv` (every OTC bond with its status and exclusion reason) and `capital_yields.csv` (trust tier per capital-market row):

```text
python -m yubi_valuation.eval.reconcile_report [--processed data/processed] [--report docs/pricing_reconciliation.md]
```

Walk-forward baseline evaluation (writes `reports/baselines.md`; needs `data/processed`):

```text
python -m yubi_valuation.eval.baselines_report [--processed data/processed] [--report reports/baselines.md]
```

Modelling constraints (as-of frequency, segment and tier features, two-scope reporting, abstention headline, rating-free features) are in `.cursor/rules/modelling-constraints.mdc`.

Bond maths (NumPy only, deterministic):

```python
from datetime import date
from yubi_valuation.pricing import Bond, price_from_yield, yield_from_price, dv01

bond = Bond(maturity=date(2031, 3, 15), coupon=0.0905, frequency=1)  # coupon as a fraction
settle = date(2026, 12, 5)
price = price_from_yield(bond, 0.0925, settle)          # clean price per 100
y = yield_from_price(bond, price, settle)               # back to 0.0925
bp_value = dv01(bond, y, settle)                        # rupees per 100 face per 1 bp
```

Regenerate the committed sample from the raw files (last 5 report dates):

```text
python -m yubi_valuation.data.sample --raw data/raw --out data/sample
```

## Layout

```text
src/yubi_valuation/
  data/         NSDL Trade Repository report loading and validation
  pricing/      bond maths: day counts, coupon schedules, holiday calendar (calendars/),
                accrued, clean/dirty, YTM solver, duration/convexity/DV01, NumPy batch
  features/     as-of valuation panel (credit, history, peers, market, liquidity);
                see docs/features.md
  models/       point-estimate baselines (last-yield, rating x tenor matrix, + market factor)
  uncertainty/  confidence metrics and calibration
  engine/       inference orchestration
  synthetic/    seeded synthetic ground-truth generator
  eval/         price-yield reconciliation, capital-yield trust tiers, as-of coupon
                frequency, abstention headline, per-segment two-scope metrics, and the
                walk-forward baseline harness (splits / regimes / harness / baselines_report)
  app/          user-facing app
  cli.py        entry point behind `make run`, `make bench`, `make app`
tests/          mirrors src/yubi_valuation, plus repository-contract tests
data/raw/       NSDL daily reports, 21 Oct to 4 Dec 2026 (git-ignored)
data/sample/    small committed sample used by `make run`
```

## Reproducibility

- `pyproject.toml` pins every direct dependency, and the build backend, with `==`.
- `requirements.lock` (runtime) and `requirements-dev.lock` (runtime plus tooling)
  pin the full transitive closure with SHA-256 hashes. Installs use
  `--require-hashes` and wheels only.
- The Docker base image is pinned by digest.
- `tests/test_repo_contract.py` fails if a pin is loosened, a lock file drifts
  from `pyproject.toml`, or the required repository layout changes.

To change a dependency, edit `pyproject.toml`, run `make lock`, and commit both
lock files.

## Submission

`SUBMISSION.md` holds the eight-section write-up, capped at 800 words.
