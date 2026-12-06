# AI audit notes: data-layer bugs found and fixed

Bugs found while building and testing the data layer (loader, master, ratings, structure,
face value, quality report, CLI). Each entry gives the symptom, the root cause and the fix.
Every fix has a regression test in `tests/data/`.

## The four named bugs

### 1. The word "a" in a rating text parsed as grade A

- **Symptom:** Free text such as "a rating of ..." produced a credit rating of `A` (notch 14)
  for bonds that had no rating.
- **Root cause:** `parse_rating` matched grade symbols case-insensitively. The English
  article "a" satisfied the pattern for `A`.
- **Fix:** In `ratings.py`, a candidate symbol is accepted only if the text as written equals
  its upper-case form. Real agency symbols are always upper-case. Lower-case look-alikes are
  skipped.
- **Test:** `tests/data/test_ratings.py`.

### 2. PUTABLE was not detected

- **Symptom:** A bond described as "PUTABLE" was classified as a plain fixed-coupon bond and
  was not abstained on.
- **Root cause:** The put pattern was `\bPUT\b`, which does not match `PUTABLE`. The word
  boundary after `PUT` fails when more letters follow.
- **Fix:** In `structure.py`, the pattern is now `\bPUT(?:T?ABLE)?\b`. It matches `PUT`,
  `PUTABLE` and `PUTTABLE`.
- **Test:** `tests/data/test_structure.py`.

### 3. Never-traded bonds were abstained on for an unknown face value

- **Symptom:** 982 bonds were all marked unsupported with `face_value_unknown`.
  Supported coverage was far too low.
- **Root cause:** Face value is inferred from trades. A bond with no trade has nothing to infer
  from, so it always looked unknown. The rule did not distinguish "traded, but the face value
  could not be inferred" from "never traded".
- **Fix:** In `structure.py`, `face_value_unknown` fires only when the bond has a last
  observed trade (`elif inputs.last_observed is not None`). Never-traded bonds are not
  penalised for face value. Only 57 traded bonds now carry this reason.
- **Test:** `tests/data/test_structure.py` and `tests/data/test_master.py`.

### 4. Crash on an empty OTC table

- **Symptom:** A day with no OTC rows, or a fixture with an empty segment, crashed the loader
  and the report. Examples: `ValueError: invalid literal for int()`, a `merge_asof` dtype
  mismatch, and a `bdate_range` failure on `NaT`.
- **Root cause:** Several helpers assumed non-empty input. An empty column has `object`
  dtype, so numeric and date coercion misbehaved. `merge_asof` needs matching datetime
  dtypes. The report took min and max of an empty date column.
- **Fix:**
  - `parse.numbers` and `parse.dates` handle empty columns, using `.astype(bool)` for the
    mask and `.astype(object)` for the output.
  - `face_value.infer_capital_faces` normalises dtypes at the top: `datetime64[ns]`, string
    ISIN, float64 for `wap` and `face_tag`.
  - `quality._section_days` handles an empty dataset.
- **Test:** the empty-segment cases in `tests/data/test_loader.py`, `test_face_value.py`,
  `test_parse.py` and `test_quality.py`.

## Other bugs found and fixed

### 5. Zero-coupon diagnostic was biased by non-discriminating rows

- **Symptom:** The "is a coupon of 0 really a zero-coupon bond?" test said most zero-coupon
  candidates were consistent with a zero-coupon price.
- **Root cause:** Short-dated and near-zero-yield prints have \(P_{zcb} = 100/(1+y)^T \approx
  100\). A par coupon bond also prices near 100, so those rows pass the test regardless. They
  were counted as evidence.
- **Fix:** `zero_coupon_consistency` keeps only informative rows, where \((1+y)^T - 1\)
  exceeds the 3% tolerance. A par bond is rejected on those rows. With the filter, 3.3% of
  336 testable bonds' rows are consistent, so a coupon of 0 is mostly a missing coupon.

### 6. `(IND)` was documented as marking a structured instrument

- **Symptom:** `docs/data_dictionary.md` and one test said `(IND)` sets `structured`.
- **Root cause:** `(IND)` is only the India Ratings agency tag. The code was right. The
  documentation and the test encoded the wrong belief.
- **Fix:** Docs and test corrected. Only `(CE)`, `(SO)` and `MLD` set `structured`.

### 7. A circular ISIN test

- **Symptom:** The ISIN validation test could pass even if the check-digit code was wrong.
- **Root cause:** The test reused the production check-digit function to build its valid
  ISINs.
- **Fix:** `tests/data/html_fixtures.py` has an independent check-digit implementation. Wrong
  type-code offsets in the fixtures (codes 15 and 18) were fixed at the same time.

### 8. An overstated "byte-for-byte" claim about the sample

- **Symptom:** Documentation said the sample files were byte-for-byte slices of the download.
- **Root cause:** The sample is re-serialised by lxml, so attribute quoting differs.
- **Fix:** Wording now says structure and cell text are preserved. A test checks the cell
  text. Regenerating the sample gives identical bytes every time.

### 9. Smaller fixes

- **`Timestamp.dayofweek` deprecation:** replaced with `day_of_week`.
- **`zip(strict=False)`** was set by an auto-fix. Changed to `strict=True` so a length
  mismatch fails loudly.
- **Hypothesis `@given` positional arguments** collided with pytest fixtures. Switched to
  keyword form.
- **A test read the first `invalid_isin` log row**, which was the capital table with count 0.
  It now selects the row by table.
- **An ambiguous-band test had an arithmetic mistake.** A face-100 case had no smaller
  denomination to be ambiguous against. Both fixtures were rebuilt.

## Known limits (not bugs, not fixed)

- A true deep discount below about 25 per 100 is silently misread by the face-value price-band
  route. It is flagged only if it falls outside the 50-150 outlier band.
- 828 bonds with coupon 0 stay abstained (`zero_coupon_ambiguous`) until the pricing core can
  solve an implied coupon.
- Callable, putable and floating bonds cannot be identified from this extract, because it has
  no call, put or benchmark fields.

## Pricing library and reconciliation (AI-assisted)

Things the AI got wrong that tests or data caught:

- **Convexity was wrong by a factor of 1/f for periodic compounding.** The second derivative of
  the discount factor `(1 + a y)^(-t/a)` is `t (t + a) (1 + a y)^(-t/a - 2)`; the code had
  `t (t/a + 1)`, which is identical only when `a = 1`. The default (annual) convention hid it.
  A finite-difference test over random bonds and every convention exposed it.
- **Zero-coupon bonds gave NaN at the bracket's lower end** (`0 * inf` from an overflowed
  discount factor), so a zero-coupon bond priced at exactly par failed to solve. Zero-amount
  cash flows now contribute 0 explicitly.
- **A strict bracket inequality in the solver** left a 2e-9 round-trip error. Fixed with an
  inclusive test plus a residual check.
- **A leap-year test expectation ignored the month-end rule** (a 28 Feb maturity makes 29 Feb
  the previous coupon date in 2024). The library was right, the test was wrong.
- **A rounding test used a value that was not a tie.** Same pattern: the code was right.
- **A first reconciliation search mixed 30/360 and ACT/365F time bases** and was biased
  towards the wrong calendar; it now scores single-trade rows with a fixed tie-break prior.

Known limits: the holiday calendar is a fixed-date stub (no lunar holidays); the coupon
frequency is inferred from reported yields, so it is look-ahead for backtests; settlement
lag T+0 versus T+1 is statistically tied in the data.

## Features panel (AI-assisted)

- As-of cut is `trade_date < t` everywhere (`features.asof.history_before`). A mutation that
  changed it to `<=` failed the leakage test, as required.
- No G-sec file is present under `data/external/`; `benchmark_source` is always
  `in_sample_aaa_curve` until one is supplied.
- Sector is keyword-derived from the issuer name (documented in `docs/features.md`); there is
  no sector field in the NSDL extract.
- Issuer-peer *imputed* ratings in the master are not copied into `rating_notch`; they appear
  only via `issuer_rating_notch` / market-implied tier so the model can tell observation from
  imputation.

## Model + uncertainty redesign (post run 1)

Mistakes Cursor made in this step (caught and fixed before / during the redesign):

### 1. ACI update direction was documented backwards (run 1)

- **Symptom:** An early unit test expected `alpha_t` to *rise* after misses.
- **Root cause:** Confusion between miscoverage `alpha` and interval width. Larger
  `alpha` shrinks the conformal quantile rank `ceil((n+1)(1-alpha))`, so misses must
  *lower* `alpha_t` to widen intervals.
- **Fix:** Corrected the ACI module docstring and the unit test. Formula unchanged:
  `alpha_{t+1} = alpha_t + gamma (alpha - err_t)`.

### 2. ACI / rolling conformal used same-day labels (run 1 ? fixed here)

- **Symptom:** Online ACI updated `alpha_t` after every *row*, so later bonds on day
  `t` saw earlier same-day coverage errors. That violates "labels strictly before the
  valuation day".
- **Root cause:** Row-wise online update without a calendar-day buffer.
- **Fix:** Both ACI and rolling conformal now buffer label feedback until the valuation
  day ends. `tests/uncertainty/test_causal_conformal.py` proves windows and consumed
  days never include the current valuation day.

### 3. Residualising against B3 lost to B1 on STALE (run 1 finding, not a code bug)

- **Symptom:** `GBM_residual` MAE 66 bps vs B1 48 bps on STALE all-supported.
- **Root cause:** Design choice, not a leak. When a recent print exists, carry-forward is
  a strong baseline; a B3 residual model does not automatically beat it.
- **Fix (this step):** Anchored residual — market-adjusted last yield within `N` days,
  else B3 — with `N` chosen on pre-test rolling-origin folds only. Run 1 archived as
  `reports/model_vs_baselines_run1.md`.

### 4. Liquidity coverage presented without a minimum-n rule (run 1)

- **Symptom:** Low-liquidity buckets with `n` as small as 8 were shown as calibrated
  coverage evidence.
- **Fix:** `MIN_COVERAGE_N = 30`; smaller buckets are labelled `insufficient sample`
  and their coverage is not reported as evidence.

### 5. Sigma training crashed on NaN OOF residuals (run 1)

- **Symptom:** `ValueError: Input y contains NaN` when fitting the sigma LightGBM.
- **Root cause:** OOF absolute errors were passed through without a finite mask.
- **Fix:** Fit sigma only on finite OOF `abs_err` rows.

### 6. Staleness table initially omitted fresh (1-day) TEST prints

- **Symptom:** TEST MAE-vs-staleness showed `1d` with `n=0`.
- **Root cause:** The table was built only from STALE/COLD-START regime masks
  (`days_since >= 3` for STALE), so fresh prints never entered the common-row set.
- **Fix:** Score staleness on the full OTC TEST fold with ordinary B1 (no force-abstain).

## Run 3: ACI fix, anchor without a cutoff, significance (after run 2)

All numbers in this section are from pre-test folds (train + calibration days) or from
`reports/model_vs_baselines.md` as written by the single run-3 pass over TEST.

### 7. ACI stepped once per row, in a batch, and was clipped (bug, fixed)

- **Symptom:** On pre-test folds ACI covered 56-65% at a 90% target, and gamma = 0.05 and
  gamma = 0.10 gave the same coverage (0.565). Run 1 on TEST had shown about 89%.
- **Diagnosis (old code, pre-test days only):** five origin days with 787 / 776 / 868 /
  829 / 767 rows. The level `alpha_t` after each day was 0.0251, 0.9449, 0.0001, 0.9999,
  0.0001 for gamma = 0.05 and 0.0501, 0.8899, 0.0001, 0.9999, 0.0001 for gamma = 0.10.
  Per-day coverage for gamma = 0.05: 0.828, 0.966, 0.055, 0.994, 0.001.
- **Root cause:** Entry 2 above moved the label feedback to the end of the day but kept
  one `update` call per row. About 800 updates of size gamma were applied in one go, so
  the effective step was about 800 x gamma. The level hit the clip bounds `1e-4` and
  `1 - 1e-4` on alternate days: a day of near-total coverage, then a day of near-zero
  coverage. Once both gammas saturate at the same bounds they give the same intervals.
  Clipping also breaks the ACI guarantee, which needs an unbounded interval when the level
  reaches zero.
- **Checked and ruled out as the main cause:** the comparison seeded both methods with
  in-sample scores. On the same days the 90th-percentile score was 1.706 in sample and
  2.028 out of sample. That costs a few points of coverage, not thirty. The error
  indicator and the sign of the update were correct.
- **Why run 1 looked fine:** run 1 stepped after every row using same-day labels (entry
  2). That is non-causal, but a per-row ACI over about a thousand rows is pulled to its
  target by construction, so the 89% said little about calibration quality.
- **Fix:** one step per valuation day on the day's miss rate; no clipping; level <= 0
  gives the whole real line, level >= 1 an empty interval; coverage and Winkler now count
  unbounded intervals instead of dropping them (`share_infinite` is reported).
- **Tests:** `tests/uncertainty/test_adaptive.py` checks, on synthetic data whose scale
  triples at a known day, that the long-run miss rate is within the theoretical bound
  `(max(a1, 1 - a1) + gamma) / (gamma T)` of alpha for gamma in 0.01 / 0.05 / 0.10, that
  static conformal misses more than 40% after the shift, that the level path does not
  depend on rows per day, and that different gammas give different paths.
- **What the redo shows:** with out-of-sample seed scores, static, ACI and rolling all
  cover 0.899-0.909 over seven pre-test days. Seven daily steps cannot separate them; the
  selected method (ACI, gamma = 0.10) is a tie-break, and the report says so.

### 8. I first let the search pick gamma = 1.0 (caught before TEST)

- **Symptom:** With daily steps I widened the gamma grid to include 0.3 and 1.0. The
  pre-test rule (within 2 points of target, then lowest Winkler) picked gamma = 1.0 on a
  Winkler margin of 2.998 vs 3.020.
- **Problem:** with gamma above alpha / (1 - alpha) = 0.111, one day in which every bond
  misses drives the level below zero and every interval is unbounded the next day. The
  margin that selected it is noise.
- **Fix:** gammas above alpha / (1 - alpha) stay in the table but are not selectable. This
  rule was added after seeing the pre-test table and before TEST was read.

### 9. Cold-start model could see the held-out bond's own history (leak, fixed)

- **Symptom:** Runs 1 and 2 reported cold-start GBM MAE of 62.3 and 49.8 bps against
  about 125 bps for B3.
- **Root cause:** The held-out ISINs were removed from training rows and B1 was forced to
  abstain, but the TEST rows of those bonds still carried `last_yield_pct`,
  `days_since_last_trade`, trade counts, own volatility and the spreads derived from the
  last yield. The model was given exactly the information the regime is meant to withhold.
- **Fix:** `eval.regimes.simulate_never_traded` blanks every own-history input; the
  cold-start model is trained, calibrated and applied on masked rows, so its anchor is
  always B3. `tests/eval/test_design_search.py` proves that corrupting those inputs does
  not change a cold-start prediction.
- **Effect:** cold-start MAE in run 3 is 65.2 bps (all supported) against 125.2 bps for
  B3. The run 1 and run 2 cold-start numbers should not be quoted.
- **Still open:** cold-start intervals under-cover on TEST (0.851 at a 90% target, all
  supported). Likely cause: the calibration bonds were also in the training rows. Not
  fixed in this run.

### 10. Market-factor adjustment was misaligned (bug, fixed) and is noisy (finding)

- **Bug:** Run 2 looked up the factor at the last trade in a table keyed by valuation day,
  which holds the factor of the *previous* trading day, and built that table from the
  fitting rows only. The adjustment was off by one trading day, and missing for prints
  that fell in the gap between fitting days and prediction days.
- **Fix:** the factor at the last print is the as-of factor of the first valuation day
  after it; the carry anchor is built once from the full as-of factor table and never
  reads an entry dated after the valuation day (`tests/models/test_anchor.py`).
- **Finding:** the adjustment itself hurts on stale bonds. Pre-test MAE at 4+ days: B1
  49.5 bps, bare market-adjusted anchor 75.9 bps, model 57.0 bps. The factor is a
  volume-weighted median over whichever high-grade bonds traded that day; its absolute
  day-to-day change on TRAIN has median 10.2 bps and maximum 130.9 bps. I kept the
  market-adjusted anchor because that was the instruction, and did not test an
  unadjusted anchor.

### 11. Run 2 read TEST twice and used hand-typed search tables (process error)

- **What happened:** After the run-2 report was written, I refreshed its staleness table
  with a separate inline script. That script scored the TEST fold a second time and put
  the anchor-N and conformal search tables into the report from values typed out of the
  first pass's printed output instead of recomputing them.
- **Why it matters:** it breaks both "TEST is read once" and "numbers come from code". No
  setting was chosen from the second read, but neither rule was followed.
- **Run 3:** `model_report` read TEST once. Wording errors in the generated text (entry
  13) were then corrected by fixing the renderer and re-rendering sections 4 to 6 from
  the tables already in the report file, without loading TEST again. The numbers quoted
  in those sentences are therefore the one-decimal values of the tables above them.

### 12. LightGBM rejects monotone constraints with absolute-error loss

- **Symptom:** `Cannot use monotone_constraints in regression_l1 objective`.
- **Fix:** the robust-loss candidate is Huber, which accepts the constraints.

### 13. Report sentence drew a conclusion the TEST table did not support

- **Symptom:** The first run-3 text ended section 4 with "in the stale buckets above,
  carry-forward B1 is the better point estimate", while on TEST the model was nominally
  ahead in `4_10d` and neither stale difference was significant. It also did not say that
  the cold-start intervals under-cover.
- **Root cause:** the sentence was unconditional, and nothing checked coverage against
  the target.
- **Fix:** the verdict is built from both bootstrap tables (pre-test and TEST) and calls a
  difference a win or a loss only when its interval excludes zero; a coverage check flags
  every regime and scope that is more than 2 points off target.

### 14. The STALE regime table still compares unequal row sets (open)

- B1 is scored on 1,152 of the 1,165 STALE rows; the other 13 have no past reported
  yield. The table shows `n` and `n_missing_pred`, and section 3 compares on common rows,
  but the regime table itself is not like for like.

### 15. Interval width was not monotone in liquidity (invariant 7)

- **Symptom:** The evaluator invariant "lower liquidity never gives a narrower interval,
  all else equal" was not enforced. `scale_sigma` only inflated rows with
  `wider_uncertainty` (modal coupon frequency); two otherwise identical rows that
  differed only in `liquidity_score` could keep the same conformal half-width, and a
  LightGBM scale model is not constrained to be monotone in liquidity.
- **Root cause:** Uncertainty scaling treated liquidity as a feature for the point /
  sigma models only, not as a hard widening rule on the interval.
- **Fix:** `scale_sigma` in `eval/rolling_origin.py` multiplies by
  \(1 + k(1-\ell)\) with \(k=\) `LIQUIDITY_WIDTH_K` (0.5), so a lower liquidity score
  cannot shrink the scale when everything else is held fixed.
- **Test:** `tests/invariants/test_liquidity_and_abstention.py`
  (`test_invariant_07_lower_liquidity_never_narrower_interval`).

### 16. Bench world passed the full panel into `cold_start_isins`

- **Symptom:** Cold-start leave-bond-out used every ISIN in the panel, not the test fold.
- **Root cause:** `cold_start_isins` expects the test-fold ISIN series.
- **Fix:** `bench/world.py` passes `frame.loc[fold=="test", "isin"]`.

### 17. `value_batch` rebuilt peer prints and `pred_contrib` per row

- **Symptom:** Batch throughput collapsed on large N (100k) because each row re-ran
  LightGBM `pred_contrib` and a full OTC last-print groupby for explanations.
- **Fix:** `build_explanations_batch` does one `pred_contrib` and one `last_prints_asof`
  scan; peer lists are cached by ISIN within the batch. Single `value` reuses a
  per-`as_of` last-print cache on the engine. Feature rows are memoised per
  `(as_of, segment, isin)`. `value_batch` predicts and prices once per distinct
  ISIN, then expands to request order.

### 18. Benchmarks mixed datasets and tiny-sample “evidence”

- **Symptom:** `reports/benchmarks.md` printed STALE/COLD accuracy and calibration
  tables on n≈24 synthetic TEST rows next to latency numbers, without labelling
  them as SYNTHETIC, and had no committed REAL-DATA section. Coverage claims
  appeared for stress scenarios with too few rows. Train memory used tracemalloc
  (Python allocations only), not peak RSS.
- **Fix:** Split REAL-DATA (`make real-data` → `reports/real_data/`, quoted into
  the bench report) from SYNTHETIC (`make bench`). Removed tiny-sample accuracy /
  calibration tables from the SYNTHETIC bench. Stress uses 500×120 worlds, 5 seeds,
  mean±sd and Wilson 95% CIs; n_test_mean < 100 → `insufficient sample`. Stress
  table adds B1/B3 MAE vs true yield. Peak RSS replaces tracemalloc. Scale is
  measured at ~4k and ~40k (extrapolate 40k if over the wall).

### 19. Wilson CI used a stricter cover count than reported coverage

- **Symptom:** First full multi-seed bench printed Wilson intervals far below the
  mean coverage (e.g. coverage 0.83 with Wilson ≈0.39) because `n_covered_truth`
  required finite bounds, while `empirical_coverage` treats ACI infinite intervals
  as covered.
- **Fix:** Count covered rows with the same NaN/infinite rules as
  `empirical_coverage`. Re-run `make bench` so the report matches.

### 20. Windows peak-RSS ctypes call used a truncated process handle

- **Symptom:** `train peak RSS (MiB)` was blank (`-`) because
  `GetProcessMemoryInfo` failed with `ERROR_INVALID_HANDLE` when the pseudo-handle
  `-1` was passed without `argtypes` on Win64.
- **Fix:** Set `GetProcessMemoryInfo.argtypes` / `restype` explicitly and read
  `PeakWorkingSetSize`. After the fix, a same-seed `build_bench_world` measured
  177.0 MiB and that row was written into `reports/benchmarks.md`.

### 21. `make run` stopped after the data stage

- **Symptom:** Reviewers would see "not implemented yet" and no valuations from
  `docker run` / `python -m yubi_valuation run`.
- **Fix:** `app/demo.py` loads `data/sample`, fits with `design_defaults`, values a
  batch on the last sample day, and prints a timed summary. Dockerfile runs as
  non-root `appuser`.

### 22. This pass: overlapping benches, a 5-seed override, a timing flake

- **Symptom:** A bench started from this session printed `40 jobs ... 5 seeds` even though `BENCH_SEEDS = (0, 1, 2)`. Stopping it showed two `python -m yubi_valuation bench` command lines (the venv launcher and the base interpreter) and eight orphaned `spawn_main` workers. An earlier session had also left two benches running at once; one was killed mid-stress after about 48 minutes and did not rewrite `reports/benchmarks.md`.
- **Root cause:** `run_benchmark` hardcoded `stress_seeds = (0, 1, 2, 3, 4)` and ignored `BENCH_SEEDS`. Five seeds are about 45 minutes here, so that run could not finish inside the time box. `make` is not on PATH, so the Makefile recipe was invoked as `.venv\Scripts\python -u -m yubi_valuation bench`.
- **Fix:** Point `run_benchmark` at `BENCH_SEEDS`, kill the 5-seed process and its workers, then run the recipe once. That run used 24 jobs, seeds `(0, 1, 2)`, exit 0, about 24.0 minutes, and wrote `reports/benchmarks.md`.
- **Other wrong output this pass:** `make test` once was 511 passed, 1 failed. The failure was Hypothesis `DeadlineExceeded` on `test_every_evidence_route_recovers_the_true_face_and_price` (343 ms over a 200 ms deadline; the rerun was 82 ms). Only that test got `@settings(deadline=None)`; it then passed. The full suite was not run again. The cold-start block in the new bench report scores `n_score = 1` on the 48-bond latency world (`coverage without = 0.000`, `with = 1.000`). That is one row, not a coverage estimate. It was left as printed; the stress table and the adversarial before/after table (width 5,175.6 bps before, 81.6 bps after, seeds 0–2) are the published numbers. (Corrected in §23.)

### 23. A verdict from n=1, and "near nominal" for 92–96% coverage

- **Symptom 1:** The SYNTHETIC bench printed a cold-start leave-ISIN verdict ("raises coverage toward the nominal target") from `n_score = 1` (coverage 0.000 vs 1.000). One row supports no verdict.
- **Fix 1:** `bench/report.py` no longer renders coverage or a verdict for that diagnostic. It prints "insufficient sample (n=N)" with N taken from the measurement, and points to the REAL-DATA summary. The real-data cold-start verdict stays as under-covers (85.1% at the 90% target); its "likely cause" is now labelled an untested hypothesis in `bench/real_data.py`, `summary.md` and `metrics.json`.
- **Symptom 2:** The stress explanation said `coverage_vs_prints` was "near nominal". It is 92.2–96.3%, above the 90% nominal; vs truth is 83.5–84.5%. Neither equals 90%. The text also asserted a cause (print noise smaller than residual to fair yield) that was never tested.
- **Fix 2:** The generator now computes both ranges from the stress table, says the cause is not verified, and gives the leading hypothesis as untested: a persistent bond-specific liquidity premium in prints that the true fair yield excludes. The test would be a zero-premium world; it has not been run.
- **Also added:** a latency line (measured on the 48-bond synthetic world, not the 4,088-bond real universe) and a throughput line (timings vary, 4k–14k valuations/s at batch 100,000).
- **Caveat:** `make bench` was not re-run in this pass (instruction). `reports/benchmarks.md` was patched to the generator's exact wording; the 3-seed numbers in it are unchanged. The next `make bench` will regenerate it from the code.

### 24. Pre-freeze review: lint was failing and one write-up claim was wrong

- **`make lint` failed** (36 ruff errors, 17 unformatted files, 4 mypy errors), mostly in the Streamlit views and the newer bench/cold-start code. The suite still passed, so nothing had flagged it. Fixed with `ruff format`, safe auto-fixes and hand edits; ruff, format check and mypy are now clean.
- **A test that could not fail:** `tests/app/test_formatters.py` asserted `code in REASON_FIX or True`. It now asserts `code in REASON_FIX`, which holds for every `ReasonCode`.
- **Dead CLI branch:** `cli.main` printed "not implemented yet" for a path argparse can never reach. Removed.
- **Wrong claim in SUBMISSION.md:** "~50% lack agency ratings". `docs/data_quality.md` §7 says 50.1% of traded bonds have no rating from any source and a further 41.4% carry only an issuer-peer imputed rating. Reworded to the measured 50.1%.
- **Mojibake:** ten double-encoded dashes/quotes in this file were repaired.
- **Out-of-sample check (new seed 777, 500 bonds x 120 days, never used before):** coverage vs prints 93.9-98.9%, vs truth 83.2-85.1% at the 90% nominal level, across baseline, rate_shock, liquidity_crunch and adversarial. Same pattern as the published seeds 0-2: conservative on prints, under-covers truth. The cause is still unverified, so it is recorded here as unresolved rather than "coverage holds".

