# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

Candidate Name: Sravani Dasari

Institution & Roll Identifier: Vellore Institute of Technology (Andhra Pradesh) | 23BCE20083

GitHub Repository Link: https://github.com/sravanidasari4488/yubi-challenge-problem2.git

Target Commit Hash: e849c6db427bbb9edfc5110a17d665c866695ebb

## 1. Problem Definition

Indian corporate bonds trade sparsely over-the-counter: across 31 NSDL Trade Repository days (21 Oct–4 Dec 2026; 4,088 traded bonds), median trades/bond is 8, 50.1% have no rating from any source, and embedded options break fixed-coupon maths. Desks require causal as-of yields/clean prices at date `t` from pre-`t` prints, calibrated per-segment intervals, and explicit abstention on unsupported structures.

## 2. Solution Approach with usecase

A trader submits `(isin, t, 1-alpha)`: (1) ISIN check-digit validation and holiday rollback; (2) structure gate returning `ABSTAIN` plus reason on options, floating/step coupons, or unknown traded face value; (3) pre-`t` feature build (carry-adjusted last OTC yield, rating/tenor peers, explicit `UNRATED` category plus as-of market-implied credit tier, causal coupon-frequency inference); (4) LightGBM residual prediction with Mondrian/ACI yield and clean-price bands (`OK`, `LOW_CONFIDENCE`, `VERY_STALE` at `>=10d`). Trade-off: market-adjusted carry beats peer matrices overall, whereas raw carry (`B1`) stays safer at `>=4d` staleness because daily high-grade factor moves (median 10.2 bps, max 130.9 bps) add mix noise.

## 3. User Interface Design

Four Streamlit pages run offline on the committed 5-day `data/sample` (`make app`; live on Render): **Valuation Card** (yield/clean-price range bar, INR band per 100 face, peer prints, SHAP attributions, `ABSTAIN` remediation hints), **Portfolio Batch** (CSV upload/export isolating bad ISINs row-by-row), **Model Health** (calibration curve, liquidity coverage, ACI path, stress table), and **Scenario Lab** (rate-shock/downgrade repricing).

## 4. System Architecture & Technical Approach

Modules (`data`, `features`, `models`, `uncertainty`, `pricing`, `engine`) take `segment` and `yield_tier` as explicit inputs. Point yield is `y_hat(x) = a(x) + g(x)`: `a(x)` is carry-adjusted last OTC yield (else `B3` peer matrix) and `g(x)` is seed-fixed, economically monotone Huber LightGBM. Expanding out-of-fold absolute residuals fit `sigma_hat(x)`, scaled by `1 + 0.5*(1-l)` for liquidity `l` and `1.5x` under modal-inferred frequency. Normalised scores `s_i = |y_i-y_hat_i|/sigma_hat_i` populate Mondrian pools `liquidity|rating|segment` (pooled fallback below `n=25`). Daily ACI updates `alpha_{t+1} = alpha_t + gamma*(alpha-err_t)` (`gamma=0.1`, unclipped; unbounded if `alpha_t<=0`). Strictly decreasing clean price `P(y)` maps `[y_lo, y_hi] -> [P(y_hi), P(y_lo)]`, preserving coverage.

## 5. Invariants, Concurrency & Edge Conditions

Nine pytest/Hypothesis invariants verify: `price(yield(price))` round-trip `<1e-9`; `dP/dy<0`; monotone price intervals; held-out overall/Mondrian coverage; strict causality (deleting rows `>=t` never alters date-`t` valuations or inferred frequency); seed determinism; liquidity monotonicity; 80%-inside-95% non-crossing; total abstention without `NaN`s. Invalid inputs raise typed errors (`MalformedIsinError`, `UnknownIsinError`, `AsOfBeforeTrainingError`, `EmptyHistoryError`). Engine caches are not thread-safe; use one engine per thread or process.

## 6. Empirical Benchmarks & Performance Metrics

Full NSDL: **ABSTAINS on 24.7% of traded bonds (1,008/4,088) and 5.2% of trades (20,661/400,542); 5,360/42,879 trade rows.** OTC TEST (5d; 21 train, 5 cal):
- **STALE**: `reconciled_only` (`n=776`) MAE **34.4 bps** (`B1` 35.4, `B3` 102.0), 90%-ACI coverage **88.4%**; `all_supported` (`n=1,165`) MAE **45.4 bps** (`B1` 47.9, `B3` 123.2), coverage **90.3%**.
- **COLD-START** (masked history): `reconciled_only` (`n=529`) MAE **55.2 bps** (`B3` 111.1), coverage **86.4%**; `all_supported` (`n=796`) MAE **65.2 bps** (`B3` 125.2), coverage **85.1%** (under-covers 90%; untested hypothesis: train/calibration bond overlap).
- **vs carry-forward `B1`, common rows** (`n=3,779`): model better by **3.7 bps** (paired bootstrap 95% CI [-5.1, -2.5]; ISIN-cluster bootstrap identical); significant at 1d and 2-3d, not significantly different at 4+ days.

Synthetic bench (i5-1235U, 15.6 GiB, Python 3.11.0; 48-bond world): single-call p50 **26.35 ms**, p99 **73.57 ms**; batch-100k **4,266.1 val/s** (4k–14k across runs). Across 7 stress scenarios (500 bonds x 120d, 3 seeds, 90% nominal), MAE is 18.9–21.1 bps; coverage is 92.2%–96.3% vs prints, 83.5%–84.5% vs truth (cause unverified; hypothesis: persistent print liquidity premium); robust training cuts adversarial width from **5,175.6** to **81.6 bps**.

## 7. Trade-Off Analysis & Scalability Limits

Statistical limit: 31 trading days leave 10.8% training rows at `>=4d` staleness (pre-test `4_10d` MAE 57.7 vs `B1` 50.7 bps), and 5 TEST days cannot separate ACI from static Mondrian. TEST was read three times (`model_vs_baselines_run1`/`run2`/`run3`); no setting was chosen from TEST, but it informed the direction of work, so results are mildly optimistic. Scaling 10x (4,000 to 40,000 ISINs) takes **2.055 s**: as-of feature building is the exact bottleneck at **55.4%** (**1.138 s**), ahead of LightGBM (**37.7%**) and conformal lookup (**6.9%**). Remedy: materialise daily peer-bucket aggregates and high-grade curves in a warm feature store.

## 8. AI Assistance Audit Log

Tools: Cursor Agent with Claude Fable 5.2 and Claude Sonnet 5.5; Claude (claude.ai) for planning and report review. 24 audit entries in `docs/ai_audit_notes.md`. **Audit entry 7 (ACI step bug):** AI stepped `alpha_t` per row (~800/day) with `(0,1)` clipping, oscillating between full and zero coverage; fixed to one unclipped daily miss-rate step satisfying `|avg_err-alpha|<=(max(a1,1-a1)+gamma)/(gamma*T)`. **Audit entry 9 (cold-start leak):** held-out bonds leaked `last_yield_pct` at test time (spurious 49.8 bps MAE); fixed via `simulate_never_traded` masking (65.2 bps) plus corruption-invariance tests.
