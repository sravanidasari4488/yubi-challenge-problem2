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
