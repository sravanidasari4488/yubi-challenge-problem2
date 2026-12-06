# Feature dictionary

Generated for `yubi_valuation.features`. Every feature for bond \(b\) on valuation date \(t\) uses **only information available at the close of date \(t-1\)** (trades with `trade_date < t`). The target is the traded yield on day \(t\) itself and is never fed back into a feature. The leakage tests in `tests/features/test_asof_leakage.py` delete or corrupt every row on or after \(t\) and require every feature column to be unchanged.

Build the panel with:

```python
from yubi_valuation.features import build_panel

panel = build_panel(trades, bond_master)  # optional gsec_path=...
```

Unsupported instruments are not in the panel (the engine abstains; see `yubi_valuation.eval.abstention`).

## Target

| Column | Definition |
|---|---|
| `target_yield_pct` | Traded yield in percent on the valuation date. For OTC rows this is the reported weighted-average yield. Capital-market rows have no reported yield → NaN. |

## Identifiers (not model inputs)

| Column | Definition |
|---|---|
| `isin` | Bond identifier. |
| `valuation_date` / `as_of` | The date \(t\) being valued. Features saw only dates `< t`. |
| `exchange`, `num_trades` | Seed-row venue and trade count (for reporting, not features). |
| `issuer_key` | Issuer cluster id (also usable as a categorical feature if desired). |
| `credit_feature_note` | Explanation tag: `rating_and_market` / `rating_only` / `no_rating_market_implied_only` / `no_rating_no_spread`. The model must surface this when no rating exists. |
| `benchmark_source` | `gsec` if a G-sec file was used, else `in_sample_aaa_curve`. |

## Credit quality

Ratings are missing for most bonds (~57 % in the loaded window). The model is required to work without a rating; `credit_feature_note` says so.

| Column | Definition |
|---|---|
| `rating_notch` | Own ordinal 1 (D) … 18 (AAA) when the rating was observed on a primary or secondary row. Issuer-peer *imputed* ratings in the master are **not** copied here. NaN if unknown. |
| `is_rating_known` | 1 if `rating_notch` is present, else 0. |
| `issuer_rating_notch` | Minimum (most conservative) known notch among the issuer's *other* bonds; if the bond itself is unrated, the issuer-wide minimum known notch. NaN if the issuer has no known rating. |
| `market_implied_spread_bps` | Median over past OTC prints \(d < t\) of \(100\,(y_{b,d} - c_{d,k})\), where \(c_{d,k}\) is the same-tenor high-grade curve on day \(d\). Falls back to the issuer's other bonds' past prints. |
| `market_implied_credit_tier` | Integer 1 (tightest / best) … 5 (widest). Equal-count quantiles of `market_implied_spread_bps` across bonds at the same `as_of`. Computed only from past data. |

## Static

| Column | Definition |
|---|---|
| `residual_tenor_years` | \(\max(0,(M - t)/365)\). |
| `tenor_bucket` | `0_1`, `1_3`, `3_5`, `5_10`, `10_plus`. |
| `coupon_pct` | Annual coupon in percent. |
| `coupon_minus_peer_median_pct` | Coupon minus leave-one-out median coupon of other bonds in the same sector × tenor bucket. |
| `issue_size_cr` | Issue size in ₹ crore (NaN if unknown). |
| `sector` | Derived from issuer-name keywords (no sector field in the extract). First match wins: `housing`, `bank`, `power`, `infrastructure`, `real_estate`, `nbfc`, `manufacturing`, `telecom`, `oil_gas`, else `other`. See `yubi_valuation.features.sector`. |
| `is_listed` | 1 listed, 0 unlisted, NaN if unknown. |
| `years_since_issue` | \(\max(0,(t - I)/365)\) when issue date is known, else NaN. |
| `segment` | `capital_market` or `otc` (the venue of the row). |
| `yield_tier` | `A` if the bond has as-of OTC history whose median price–yield gap is ≤ 5 bps under the reconciled convention; else `B`. As-of, not the full-sample capital trust tier. |
| `coupon_frequency` | Coupons per year inferred as of \(t\) from earlier OTC prints (`yubi_valuation.eval.frequency`). |
| `wider_uncertainty` | True when frequency came from the modal prior (never seen / no fit). |

## Own history

| Column | Definition |
|---|---|
| `last_yield_pct` | Most recent reported OTC yield with `trade_date < t`. |
| `days_since_last_trade` | Calendar days since the latest print of this bond before \(t\). NaN if never traded. |
| `n_trades_5d` / `10d` / `20d` | Sum of `num_trades` over prints in the last 5 / 10 / 20 trading days of the loaded window strictly before \(t\). |
| `last_trade_size` | `face_value_traded` of the most recent print before \(t\). |
| `own_yield_vol_bps` | \(100 \cdot \operatorname{std}\) of past reported OTC yields (NaN if fewer than 2). |
| `never_traded` | 1 if the bond has no print before \(t\). |
| `days_since_last_yield` | Calendar days since the print behind `last_yield_pct`. Can exceed `days_since_last_trade` when the latest print was on the capital-market segment (no reported yield). NaN if no past yield. |
| `prior_trade_count` | Sum of `num_trades` over every print of this bond before \(t\); 0 if never traded. |

## Anchor (added at model time, `yubi_valuation.models.anchor`)

These are not panel columns from `build_panel`; they are derived from as-of panel columns when the model is fitted or applied.

| Column | Definition |
|---|---|
| `carry_anchor_pct` | \(y_b(d^\star) + (m_{t^-} - m_{d^\star})\): last reported yield moved by the market factor since that print. \(m_{d^\star}\) is `market_factor_pct` on the first valuation day after \(d^\star\) (at most \(t\)), so a previous-day print gets zero adjustment. NaN if the bond has no past yield. No cutoff on staleness. |
| `anchor_yield_pct` | `carry_anchor_pct` when it exists, else the B3 matrix quote (cold start). The GBM predicts the target minus this. |
| `anchor_type` | `carry` or `b3`. |
| `staleness_days` | `days_since_last_yield` for carry-anchored rows, NaN otherwise. |
| `anchor_minus_peer_bps` | \(100 \cdot\) (`anchor_yield_pct` − B3 quote of the bond's rating × tenor bucket). Zero for B3-anchored rows. |

In the COLD-START regime every own-history column above (and `market_implied_*`, `yield_tier`, `coupon_frequency`, `liquidity_score`) is reset to its never-traded value by `eval.regimes.simulate_never_traded`, in training, calibration and prediction.

## Peers (rating-band × tenor, excluding self)

Rating band: `AA_plus` (notch ≥ 16), `A` (12–15), `BBB` (9–11), `sub_BBB`, or `NR` if no rating. Effective notch = own known, else issuer.

| Column | Definition |
|---|---|
| `peer_median_yield_1d` | Median OTC yield of peers on the last trading day before \(t\). |
| `peer_mean_yield_1d` | Leave-one-out mean on that day. |
| `peer_dispersion_1d` | Peer standard deviation that day. |
| `peer_count_1d` | Peer count after excluding self. |
| `peer_*_5d` | Same statistics pooled over the previous 5 trading days. |
| `spread_to_rating_curve_bps` | \(100\,(\texttt{last_yield_pct} - \texttt{peer_median_yield_1d})\). |
| `same_issuer_yield_pct` | Leave-one-out median past OTC yield of other bonds of the same issuer. |

## Market backdrop

| Column | Definition |
|---|---|
| `market_factor_pct` | Volume-weighted median yield of liquid high-grade (AA and above) OTC prints on the last day before \(t\). |
| `market_factor_chg_1d_bps` | 1-session change of the market factor, in bps. |
| `market_factor_chg_5d_bps` | 5-session change, in bps. |
| `benchmark_yield_pct` | Same-tenor benchmark: G-sec yield if `data/external/gsec.csv` (columns `date,tenor_years,yield_pct`) is present and has a date before \(t\); otherwise the in-sample AAA/AA curve in the bond's tenor bucket. |
| `spread_to_benchmark_bps` | \(100\,(\texttt{last_yield_pct} - \texttt{benchmark_yield_pct})\). |

**No G-sec file is currently shipped.** Spreads are to the in-sample AAA/AA curve; `benchmark_source = in_sample_aaa_curve`. To use a G-sec curve, place `data/external/gsec.csv` or pass `gsec_path=` to `build_panel`.

## Liquidity

| Column | Definition |
|---|---|
| `liquidity_score` | \(\frac13 s_{\text{fresh}} + \frac13 s_{\text{count}} + \frac13 s_{\text{size}}\) in \([0,1]\). Freshness \(\exp(-\text{days}/20)\); count \(\min(1, n_{20d}/20)\); size \(\min(1, \log(1+\text{size})/\log(1+10^8))\). Never traded → 0. Used later for conditional calibration. |
