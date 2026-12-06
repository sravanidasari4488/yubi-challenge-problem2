# Live Defense Notes — Problem 2 (Illiquid Bond Valuation & Uncertainty Calibration)

25 likely live-defense questions with concise, code-accurate answers grounded in `src/yubi_valuation/`.

---

## Part A — Uncertainty Quantification (Conformal, Exchangeability, ACI, Mondrian)

### Q1. Why split conformal prediction instead of Bayesian credible intervals or bootstrap intervals?
- **No parametric likelihood:** OTC Indian corporate bond residuals are heavy-tailed, skewed, and clustered by issuer/day. A Gaussian or Student-$t$ Bayesian likelihood is misspecified out of the box, and misspecified priors yield miscalibrated credible intervals.
- **Computational cost:** Bootstrap prediction intervals around a 300-tree LightGBM (`models/gbm.py`) require refitting dozens of ensembles per rolling origin and still underestimate tail variance without residual resampling corrections.
- **Exact finite-sample mechanics (`uncertainty/conformal.py`):** Split conformal wraps any point model $\hat{y}(x)$ and scale model $\hat{\sigma}(x)$ in $O(n \log n)$ sort time via $s_i = |y_i - \hat{y}_i| / \hat{\sigma}(x_i)$ and $q = s_{(\lceil (n+1)(1-\alpha) \rceil)}$, adding only **4.0%–6.9%** of runtime at 4k–40k ISINs (`reports/benchmarks.md`).

### Q2. What exact mathematical guarantee does split conformal give — and what does it NOT guarantee?
- **Gives:** Under exchangeability of calibration and test scores, finite-sample **marginal** coverage $\mathbb{P}(Y_{\text{test}} \in [\hat{y} - q\hat{\sigma}, \hat{y} + q\hat{\sigma}]) \ge 1 - \alpha$ (`conformal_quantile` in `uncertainty/conformal.py`), regardless of the data distribution or accuracy of $\hat{y}$ and $\hat{\sigma}$.
- **Does NOT give:**
  1. **Individual / $X$-conditional coverage** $\mathbb{P}(Y \in C(X) \mid X = x) \ge 1 - \alpha$ (impossible distribution-free for continuous $X$ with finite width).
  2. **Coverage under distribution shift / time-series dependence** without adaptation.
  3. **Coverage of latent noiseless fair value** when calibrated on noisy trade prints (`reports/benchmarks.md`: 92.2%–96.3% vs prints, 83.5%–84.5% vs `true_fair_yield_pct`).
  4. **Coverage on unseen bond groups** when calibration reuses training bonds (`COLD-START` TEST: 85.1% vs 90% nominal).

### Q3. Why does exchangeability fail in Indian corporate bond markets, and what breaks when it fails?
- **Why it fails:** Bond residuals form a non-stationary time series (`uncertainty/adaptive.py`): RBI policy surprises, liquidity crunches, credit downgrades, and daily composition changes in traded bonds create serial correlation and volatility clustering. Conditioning on history up to $t-1$, day-$t$ normalised scores are not exchangeable with last week's calibration scores.
- **What breaks:** A static quantile $q$ from a quiet calibration window systematically under-covers after a volatility spike or rate shock (`tests/uncertainty/test_adaptive.py` shows static conformal missing $>40\%$ after a $3\times$ scale shift) and over-covers when volatility subsides.

### Q4. How does Adaptive Conformal Inference (ACI) fix non-exchangeability, and why must it step per day without clipping?
- **Update rule (`uncertainty/adaptive.py`):** Gibbs & Candes (2021) adjust the effective miscoverage level after observing day $d$'s realised miss rate $\text{err}_d \in [0, 1]$:
  $$\alpha_{d+1} = \alpha_d + \gamma (\alpha - \text{err}_d).$$
  When $\text{err}_d > \alpha$, $\alpha_{d+1}$ decreases, selecting a higher quantile of the Mondrian score pool and widening tomorrow's intervals.
- **Why daily, unclipped steps:** Labels for day $d$ arrive together after close. Stepping once per bond-day row (~800 rows/day) multiplies $\gamma$ by ~800 and causes bang-bang oscillation (`docs/ai_audit_notes.md`, entry 7). Leaving $\alpha_t$ unclipped (returning $(-\infty, +\infty)$ if $\alpha_t \le 0$ and $\emptyset$ if $\alpha_t \ge 1$) preserves the telescoping bound $|\frac{1}{T}\sum_{d=1}^T \text{err}_d - \alpha| \le \frac{\max(\alpha_1, 1-\alpha_1) + \gamma}{\gamma T}$.
- **Honest limit here:** The bound scales as $1/(\gamma T)$. Over $T = 5$ TEST days (and 7 pre-test selection days), ACI ($\gamma = 0.1$) cannot statistically separate from static Mondrian (`reports/model_vs_baselines.md` §1).

### Q5. Why use Mondrian conformal grouped by `liquidity_bucket|rating_band|segment`, plus explicit $\hat{\sigma}$ scaling?
- **Problem with pooled conformal:** Marginal 90% coverage can be achieved by covering 95% of liquid AAA bonds and 70% of illiquid BBB bonds — failing exactly where desk risk is highest.
- **Two-layer defence:**
  1. **Local scale (`models/gbm.py` + `eval/rolling_origin.py`):** Out-of-fold absolute residuals train $\hat{\sigma}(x)$, then `scale_sigma` multiplies by $(1 + 0.5(1 - \ell))$ for liquidity score $\ell \in [0, 1]$ and by $1.5\times$ when `wider_uncertainty=True` (enforcing Invariant 7: lower liquidity never yields a narrower interval, all else equal).
  2. **Group-conditional quantiles (`uncertainty/mondrian.py`):** `mondrian_key` partitions calibration scores by `liquidity_bucket|rating_band|segment`, guaranteeing finite-sample group-level calibration whenever a group has enough calibration scores.

### Q6. What happens when a Mondrian group is sparse?
- **Fallback rule (`uncertainty/mondrian.py`):** With only 5 calibration days (~4,027 STALE calibration rows), rare buckets like `low|sub_BBB|otc` or `low|A|otc` have fewer than `MIN_GROUP_SIZE = 25` finite scores.
- **Behaviour:** `MondrianConformal.quantile_for` falls back to `conformal_quantile(self.pooled_scores, alpha)`, logs a warning, and records the key in `fallback_groups` (4 groups in the full NSDL run, surfaced in `reports/model_vs_baselines.md`). In evaluation (`uncertainty/diagnostics.py`), slices with $n < 30$ are labelled `insufficient sample` rather than claiming noisy coverage.

---

## Part B — Target Choice, Pricing Maths, Regimes & Leakage

### Q7. Why predict yield (`target_yield_pct`) instead of clean price directly?
- **Coupon/tenor confounding:** Two plain-vanilla bonds from the same issuer at the same credit risk can trade at clean prices of ₹94 and ₹106 purely because one pays a 6.5% coupon and the other 9.2%, or because pull-to-par shrinks price variance as maturity approaches.
- **Comparability:** Yield-to-maturity puts cross-sectional peers, the high-grade market factor (`market_factor_pct`), and carry-forward anchors (`anchor_yield_pct`) in stationary, additive basis-point units where economic monotone constraints (`credit -1`, `market +1`, `liquidity -1`, `tenor +1` in `models/gbm.py`) hold cleanly.

### Q8. Does mapping a yield interval through non-linear bond pricing distort coverage?
- **No — coverage is preserved identically on finite-price rows (`pricing/` + `tests/uncertainty/test_price_interval.py`):** For any fixed-coupon bond with positive cash flows before maturity, clean price $P(y)$ is strictly decreasing and continuous in yield ($\partial P / \partial y < 0$, Invariant 2).
- **Exact image:** Because $P$ is strictly monotone decreasing, $y \in [y_{\text{lo}}, y_{\text{hi}}] \iff P(y) \in [P(y_{\text{hi}}), P(y_{\text{lo}})]$ (Invariant 3). Non-linearity (convexity) makes the price interval asymmetric around $P(\hat{y})$, which is economically right (duration rises at lower yields), while preserving exact probability mass (`reports/model_vs_baselines.md` §6: yield coverage = price coverage = 0.903 on STALE `all_supported`).

### Q9. How does COLD-START differ from STALE in feature engineering, anchoring, and calibration?
- **STALE (`eval/regimes.py`):** Bonds with prior trades (`never_traded == 0`, `days_since_last_trade >= 3` in regime tables). Anchor `a(x)` in `models/anchor.py` is carry-adjusted last OTC yield $y_b(d^\star) + (m_{t^-} - m_{d^\star})$.
- **COLD-START (`eval/regimes.py`):** Deterministic SHA-1 holdout of 1-in-5 TEST ISINs (`COLD_START_MODULUS = 5`), withheld from train and calibration. `simulate_never_traded` blanks all own-history columns (`last_yield_pct`, `carry_anchor_pct`, `own_yield_vol_bps`, `market_implied_*`, `coupon_frequency`), zeros trade counts and `liquidity_score`, sets `yield_tier = "B"` and `wider_uncertainty = True`, and forces `a(x)` to `B3` (rating $\times$ tenor peer matrix + market shift) while `B1` must abstain.
- **Calibration gap:** On TEST (`all_supported`), STALE hits **90.3%** at 90% nominal, whereas COLD-START hits **85.1%** (under-covers by 4.9 pp). Untested hypothesis: the cold-start model's calibration rows were masked rows of bonds that *also* appeared unmasked in training on earlier days, making calibration residuals slightly smaller than residuals on truly unseen issuers/ISINs.

### Q10. Why does `GBM_anchored` beat `B1` overall (-3.7 bps on TEST) yet fail to beat `B1` at 4+ days staleness?
- **Composition (`reports/model_vs_baselines.md` §§3–4):** 77.2% of training rows are 1–3 days stale (`1d`: 55.4%, `2_3d`: 21.8%), where the model beats `B1` significantly (`1d`: -4.4 bps, `2_3d`: -3.3 bps on TEST paired bootstrap). Only 10.8% of training rows are $\ge 4$ days stale.
- **Noisy market-factor adjustment:** `carry_anchor` adds $(m_{t^-} - m_{d^\star})$, where $m_d$ is the daily volume-weighted median of traded high-grade bonds (`features/market.py`). Day-to-day changes in *which* high-grade bonds trade create mix noise (median move 10.2 bps, max 130.9 bps on TRAIN). Over 4+ days, bare carry + market factor (`anchor` MAE 77.0 bps on pre-test `4_10d`) is much noisier than raw carry `B1` (50.7 bps); LightGBM claws back most of that gap (57.7 bps pre-test; 50.6 vs 54.9 bps on TEST, not significant), but raw `B1` remains safer at $\ge 4$d.

### Q11. How does the codebase guarantee zero look-ahead leakage?
- **Four structural layers:**
  1. **Strict `< as_of` filtering (`features/asof.py`):** `history_before(trades, as_of)` enforces `trade_date < require_as_of(as_of)`.
  2. **Causal coupon frequency (`eval/frequency.py`):** `infer_frequency_asof` inspects price-yield pairs strictly before $t$ (`tests/eval/test_frequency.py` deletes rows $\ge t$ and asserts byte-identical output).
  3. **Causal market factor alignment (`models/anchor.py`):** `market_factor_pct` on valuation day $v$ stores $m_{v^-}$; `carry_anchor` reads $m_{d^\star}$ from the first valuation day strictly after $d^\star$ (at most $t$).
  4. **Fold leak guard (`eval/leak_guard.py` + Invariant 5):** `allow_folds("train", "calibration")` and `assert_no_test_rows` raise if `fold == "test"` enters fitting, and `tests/invariants/` proves deleting all trades on/after $t$ never changes any valuation at $t$.

### Q12. Why abstain on 24.7% of traded bonds, and what are the exact abstention gates?
- **Why:** Pricing callable, putable, floating-rate, step-coupon, perpetual, amortising, tax-free, or market-linked debentures with a plain fixed-coupon YTM formula produces systematically wrong cash flows — silently quoting them corrupts downstream risk. Those 24.7% of bonds (1,008/4,088) account for only **5.2% of trades** (20,661/400,542).
- **Two-stage gate:**
  1. **Static structure gate (`data/structure.py`):** Regex + cash-flow checks mark `bond_master.is_supported = False` (`UNSUPPORTED_INSTRUMENT`). Unknown face value triggers abstention *only* if the bond has traded and dirty/clean reconciliation still could not infer face (`docs/ai_audit_notes.md` entry 3).
  2. **Runtime policy gate (`engine/policy.py`):** `decide_status` abstains on `PAST_MATURITY` ($\le 0$d), `NEAR_MATURITY` ($< 7$d), `INSUFFICIENT_PEERS` (`peer_count_5d < 5`), `PRICING_FAILED`, or `INTERVAL_TOO_WIDE` ($> 400$ bps at 90%-equivalent width), and flags `LOW_CONFIDENCE` on `INTERVAL_WIDE` ($150\text{–}400$ bps) or `VERY_STALE` ($\ge 10$d).

### Q13. Why report `reconciled_only` and `all_supported` side by side, and how are `segment` and `yield_tier` used?
- **Two scopes (`eval/reconcile.py`, `eval/scoring.py`):** OTC trade reports carry dirty/clean prices and reported yields that do not always reconcile under standard Indian day-count conventions (`reconciled_only` keeps rows within reconciliation tolerance; `all_supported` keeps every supported OTC print). Reporting `reconciled_only` alone (STALE MAE 34.4 bps) would hide messy real-world settlement prints (`all_supported` MAE 45.4 bps).
- **Segment & tier:** `segment` (`otc` vs `capital_market`) and `yield_tier` (`A` vs `B` prefix of `trust_tier`) are categorical features in `models/gbm.py`, and `segment` is part of `mondrian_key` so exchange (`capital_market`) prints inform cross-sectional features without pooling calibration with OTC prints.

### Q14. What happens when a bond's coupon frequency cannot be inferred before date $t$?
- **As-of inference (`eval/frequency.py`):** Before $t$, if a bond has clean price + yield prints away from par, `infer_frequency_asof` picks the frequency (annual/semi-annual/quarterly/monthly) minimising cash-flow price error.
- **Fallback + widening:** If the bond has never traded before $t$ or traded only near par where frequency is unidentifiable, it receives the pre-$t$ modal frequency (annual = 1) **and** `wider_uncertainty = True`, which `scale_sigma` (`eval/rolling_origin.py`) multiplies by `1.5x` so cash-flow schedule uncertainty is reflected in interval width.

### Q15. Why is synthetic stress coverage 92.2%–96.3% vs prints and 83.5%–84.5% vs truth at a 90% nominal target?
- **Facts (`reports/benchmarks.md`):** Neither equals 90%, across all 7 scenarios including `baseline`.
- **Mechanism (unverified leading hypothesis):** Mondrian/ACI calibrates on noisy observed prints (`target_yield_pct`), whereas truth evaluation scores against the Nelson–Siegel generator's `true_fair_yield_pct` (`synthetic/evaluate.py`). Because synthetic prints include a persistent bond-specific liquidity premium excluded from `true_fair_yield_pct`, the model tracks prints more closely than noiseless fair yield — making intervals conservative vs prints and ~5–6 pp narrow vs latent truth. Verifying this requires re-simulating with zero liquidity premium.

### Q16. How did you cut adversarial interval width from 5,175.6 bps to 81.6 bps, and why only in `synthetic/`?
- **Failure mode:** Injecting $\pm 500$ bp fat-finger prints and wash trades into TRAIN (`synthetic/simulate.py`) caused near-zero $\hat{\sigma}(x)$ on clean-looking pockets paired with huge calibration outliers, blowing up normalised scores $s_i = |y_i - \hat{y}_i|/\hat{\sigma}_i$ into the hundreds.
- **Fix (`synthetic/robust.py`, `synthetic/evaluate.py`):** (1) Peer-bucket (`rating_band x tenor_bucket`) winsorisation of train/cal targets at $\text{median} \pm \min(3 \times 1.4826 \times \text{MAD}, 200\text{ bps})$ (floor $\pm 25$ bps), leaving TEST untouched; (2) MAD floor on $\hat{\sigma}$ ($\ge 5$ bps); (3) capping normalised conformal scores at `_MAX_NORMALISED_SCORE = 20.0`. Kept synthetic-only to respect the freeze on the real-data TEST model after run 3.

### Q17. Why is `libgomp1` unpinned in `Dockerfile` when every Python dependency and base image is pinned?
- **Reproducibility contract (`Dockerfile`, `tests/test_repo_contract.py`):** Base image is pinned by SHA-256 digest (`python:3.11.18-slim-bookworm@sha256:ef56ae98...`), `pyproject.toml` uses exact `==`, and `requirements.lock` enforces `--require-hashes --only-binary :all:`.
- **Why `libgomp1` is unpinned:** Debian security/point-release mirrors prune superseded patch revisions of `libgomp1`, which broke cloud Docker rebuilds when `=12.2.0-14+deb12u1` disappeared. LightGBM only links against the stable `libgomp.so.1` ABI. For strict air-gapped builds, pre-bake `libgomp1` into an internal digest-pinned base image.

### Q18. You read TEST three times (`run1`, `run2`, `run3`). How do you defend against TEST snooping?
- **Full transparency (`reports/model_vs_baselines.md`, `SUBMISSION.md` §7):** Earlier reports (`model_vs_baselines_run1.md`, `run2.md`) are committed intact. Zero hyper-parameters, thresholds, or conformal gammas were picked on TEST (`huber_300` and `aci, gamma=0.1` were chosen via automated pre-test rolling-origin tables in `eval/rolling_origin.py` (`run_design_search`)).
- **Residual optimism acknowledged:** Reading run 1/2 TEST tables motivated switching from a `B3` anchor to a carry anchor and closing the cold-start leak (which actually *worsened* cold-start MAE from a leaked 49.8 bps to an honest 65.2 bps). After run 3, TEST was frozen (`eval/cold_start_diagnostic.py` runs strictly on pre-test folds).

---

## Part C — Five "What-If" System Changes (With Exact Modules to Edit)

### Q19. What if the evaluator says: "Now require 99% coverage ($\alpha = 0.01$)"?
- **What breaks immediately if you only pass `confidence=0.99`:**
  1. **Finite-sample quantile ceiling (`uncertainty/conformal.py`):** `conformal_quantile` computes $k = \lceil (n+1)(1 - 0.01) \rceil$. Whenever a Mondrian group has $n < 99$ calibration scores, $\lceil 0.99(n+1) \rceil > n$ clips to $n$ (the sample maximum), which mathematically **cannot** guarantee 99% coverage! Right now `MIN_GROUP_SIZE = 25` (`uncertainty/mondrian.py`) is sized for 90%, not 99%.
  2. **Abstention policy (`engine/policy.py`):** `decide_status` checks 90%-equivalent width against `abstain_width_bps = 400.0`, which stays coherent, but actual returned 99% intervals will be ~1.7–2.2x wider and need tail stability.
  3. **ACI step stability (`uncertainty/adaptive.py`):** At $\alpha = 0.01$, $\alpha / (1 - \alpha) \approx 0.0101$. With current `gamma = 0.1`, a single day with a 15% miss rate drives $\alpha_{t+1} = 0.01 + 0.1(0.01 - 0.15) = -0.004 \le 0$, making *every* interval $(-\infty, +\infty)$ the next day!
- **Exact modules to change:**
  - `uncertainty/mondrian.py`: Raise `MIN_GROUP_SIZE` from `25` to `max(100, int(np.ceil(1 / alpha)) + 20)` (~120) or coarsen `mondrian_key` to `liquidity_bucket|segment` so pools exceed 100 scores.
  - `eval/splits.py` / `eval/model_fit.py`: Expand `n_calibration` from `5` days to `8–10` days (or use out-of-fold rolling calibration scores) to thicken tail quantiles.
  - `uncertainty/adaptive.py` & `eval/rolling_origin.py` (`run_design_search`): Scale `gamma` proportionally to $\alpha$ (e.g. `gamma <= 0.005` so $\gamma < \alpha/(1-\alpha)$).

### Q20. What if the evaluator says: "Now halve single-valuation latency (p50 26.35 ms -> ~13 ms)"?
- **Where the 26.35 ms goes today:** In `reports/benchmarks.md`, `ValuationEngine.value` (`engine/service.py`) already caches `_feature_day_cache[(as_of, segment)]` after the first call on a date, yet per-call overhead remains in pandas DataFrame slicing, per-call `predict_with_anchors` DataFrame setup, and `build_explanation` (`engine/explain.py`), which runs LightGBM `pred_contrib=True` (SHAP) and scans `last_prints_asof` peer comparables on every single call.
- **Exact modules to change:**
  - `engine/service.py`: Pre-materialise a dict `dict[(as_of, isin), PrecomputedRow]` of NumPy feature vectors and anchor values on engine warm-up instead of slicing pandas DataFrames per `value()` call; add `include_explanation: bool = False` fast path.
  - `engine/explain.py`: Cache peer comparable lists by `(as_of, rating_band, tenor_bucket)` instead of filtering per ISIN, and compute `pred_contrib` lazily only when explanations are requested (SHAP trees take ~2–3x longer than raw `Booster.predict`).
  - `models/gbm.py`: Call `booster.predict(x_row_numpy, num_threads=1)` directly on a 1D C-contiguous `float64` array (avoiding OpenMP thread-spawn overhead and pandas `Categorical` conversion on `n=1`, which drops single-row LightGBM inference under 0.5 ms).

### Q21. What if the evaluator says: "Now 100x the universe (4,088 -> ~400,000 ISINs)"?
- **What breaks at 400k ISINs:** Scale benchmarks (`reports/benchmarks.md`) show 40k ISINs take **2.055 s**, with feature building at **55.4% (1.138 s)** and LightGBM at **37.7% (0.774 s)**. Extrapolating to 400k ISINs:
  1. `features/panel.py` + `features/peers.py`: Leave-one-out peer statistics and `build_panel` across 400k $\times$ $T$ bond-days will blow past 16 GiB RAM if materialised as a single eager pandas DataFrame.
  2. `engine/service.py`: Unbounded `self._feature_day_cache` and `self._last_prints_cache` will leak GiBs of RAM across multiple `as_of` dates.
  3. `eval/frequency.py`: `build_evidence` scanning all historical OTC rows in Python/pandas at startup becomes a multi-minute cold boot.
- **Exact modules to change:**
  - `features/peers.py` & `features/market.py`: Pre-aggregate sufficient statistics `(sum, sum_sq, count, quantiles)` per `(date, rating_band, tenor_bucket)` once per day; leave-one-out subtraction is then $O(1)$ arithmetic per bond instead of group-rescanning.
  - `features/panel.py` & `data/loader.py`: Move from CSV + in-memory pandas to partitioned Parquet/DuckDB or Polars lazy scans partitioned by `trade_date`.
  - `engine/service.py`: Bound `_feature_day_cache` with an `functools.lru_cache` / byte-budgeted LRU and chunk `value_batch` in slices of 25,000 ISINs so peak RSS stays flat (<500 MiB).

### Q22. What if the evaluator says: "Now one new bond or trade print arrives every second (streaming)"?
- **What breaks today:** `ValuationEngine` (`engine/service.py`) assumes an immutable batch of EOD `trades` and `master` tables, non-thread-safe dict caches (`_feature_day_cache`, `_last_prints_cache`), and a strictly pre-day `< as_of` boundary (`features/asof.py`).
- **Exact modules to change:**
  - `features/asof.py`: Promote timestamps from normalized `trade_date` (`datetime64[ns]` at midnight) to full `trade_timestamp` (`< as_of_ts`) so intraday causality is exact to the millisecond.
  - `engine/service.py`: Replace `self._master_by_isin` and caches with an immutable copy-on-write state snapshot (`EngineSnapshot` swapped atomically under a `threading.RLock`) so reader threads never block or see torn state while an ingestion worker appends new bonds/prints; for a newly registered ISIN, append its `master` row and route immediately through the `B3`-anchored cold-start path without refitting LightGBM.
  - `features/peers.py` & `features/market.py`: Maintain rolling online sketches (e.g. t-digest / sliding-window deque per `rating_band x tenor_bucket`) updated in $O(\log K)$ per print.
  - `uncertainty/adaptive.py`: Keep model refits daily/weekly offline, while replacing daily `ACIState.step` with an event-time exponentially weighted miss tracker (decayed by print timestamp, respecting settlement reporting lag so labels are only consumed once settled).

### Q23. What if the evaluator says: "Now the rating of 10% of bonds is missing (or 10% of rated bonds suddenly lose ratings)"?
- **Nothing crashes — this is milder than current production data!** On full NSDL, **50.1%** of traded bonds already have no rating from any source and another **41.4%** rely on conservative `issuer_peer` floor notches (`docs/data_quality.md` §7).
- **How the current code handles it (`data/master.py`, `features/panel.py`):** Missing rating is never imputed with a fake numeric notch; `is_rating_known = 0`, `rating_band = "UNRATED"`, and `market_implied_credit_tier` supplies a causal yield-derived tier from pre-$t$ spreads.
- **What I would still improve if 10% of previously rated bonds drop ratings dynamically (rating withdrawal = adverse credit signal):**
  - `data/ratings.py` & `features/panel.py`: Distinguish *never rated* (`UNRATED_INITIAL`) from *rating withdrawn / suspended* (`RATING_WITHDRAWN`, detected when an ISIN had a non-null rating before $t$ and blank/WD on day $d < t$), because rating withdrawal carries strong widening risk.
  - `uncertainty/mondrian.py`: With only 10% unrated instead of 50.1%, the `...|UNRATED|otc` Mondrian buckets shrink by $5\times$ and may drop below `MIN_GROUP_SIZE = 25`; verify `fallback_groups` or merge `UNRATED` with its `market_implied_credit_tier` inside `mondrian_key`.

---

## Part D — Limits of 31 Days of Data & One-Year Roadmap

### Q24. What are the concrete limits of 31 trading days of NSDL data, and what would you do with one full year (~250 trading days)?
- **What 31 days cannot do:**
  1. **Thin stale tail:** A bond cannot even be observed 30-days stale inside a 31-day window; $\ge 4$d stale rows are only 10.8% of training (`reports/model_vs_baselines.md` §3).
  2. **No macro/credit cycle:** One 6-week window contains no RBI rate cycle, budget shock, or March year-end liquidity squeeze; ACI over 5 TEST days is indistinguishable from static conformal.
  3. **Noisy market factor:** Daily high-grade median shifts swing up to 130.9 bps from bond-mix turnover.
  4. **Coupon frequency & face inference:** Many illiquid ISINs trade zero or one time in 31 days, forcing modal coupon frequency (`wider_uncertainty=True`).
- **What changes with 1 year (~250 trading days), by module:**
  - `features/market.py` & `pricing/`: Replace the noisy traded-bond median factor with an actual daily FBIL/CCIL G-Sec par curve (`gsec_path` hook already wired in `features/panel.py`) + AAA corporate spread curve, eliminating mix-shift noise in `models/anchor.py` (`carry_anchor`).
  - `models/gbm.py`: Fit staleness-horizon interaction features (or separate models for `1–3d` carry vs `4+d` mean-reverting spread-to-G-Sec) with thousands of `10plus`-day stale examples.
  - `eval/model_fit.py` & `eval/cold_start_diagnostic.py`: Calibrate cold-start Mondrian pools on a disjoint **bond holdout** (`leave-ISIN` calibration, fixing the 85.1% under-coverage) and validate ACI across 50+ rolling TEST days spanning real rate/credit events.
  - `uncertainty/mondrian.py`: Raise `MIN_GROUP_SIZE` to 100+ with zero pooled fallbacks.

### Q25. If you had to name the two weakest points of the current system before the evaluator finds them, what are they?
1. **Cold-start under-coverage on real NSDL (85.1% vs 90% target on `all_supported`, `reports/real_data/summary.md`):** Point MAE beats `B3` nearly $2\times$ (65.2 vs 125.2 bps), but calibration reused training ISINs on later masked days rather than holding out a separate calibration ISIN cohort (`eval/cold_start_diagnostic.py` implements the pre-test leave-ISIN check; with more bonds/days, `eval/model_fit.py` should split calibration by ISIN for `REGIME_COLD_START`).
2. **Stale ($\ge 4$d) point estimates do not beat plain carry-forward `B1` (`reports/model_vs_baselines.md` §4):** Pre-test bootstrap favours `B1` by 7.0–8.4 bps at `4_10d` and `10plus`, and TEST is statistically tied. Until an external daily G-Sec/AAA benchmark curve replaces the noisy traded-bond median in `features/market.py`, shrinking the market-factor weight toward zero as `staleness_days` grows (or blending `B1` and `GBM_anchored`) is safer for very stale names.
