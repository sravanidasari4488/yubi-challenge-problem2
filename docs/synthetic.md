# Synthetic market generator

The package `yubi_valuation.synthetic` builds a seeded Indian corporate-bond market
whose **true fair yield is known** on every bond-day. Observed trade yields equal that
truth plus microstructure noise. That lets us measure **calibration error against
truth**, not against noisy prints.

## Yield decomposition

\[
y^\star_{i,t}
= \mathrm{NS}(\tau_i;\beta_t)
+ s(\mathrm{rating}_i)\,(1 + \kappa S_t)
+ u_{\mathrm{issuer}(i)}
+ \ell_i
\]

| Symbol | Meaning |
|---|---|
| \(\mathrm{NS}\) | Nelson–Siegel zero curve; factors \((\beta_0,\beta_1,\beta_2)\) follow independent Gaussian random walks (one step per trading day). Optional parallel level shock adds to \(\beta_0\). |
| \(s(\mathrm{rating})\) | Base credit spread by notch (AAA thin, sub-IG wide); missing rating uses a stand-in spread, never an imputed notch. |
| \(S_t\) | Latent market-stress AR(1) factor that scales every credit spread. |
| \(u_j\) | Issuer-level Gaussian random effect. |
| \(\ell_i\) | Liquidity premium that rises with the bond's illiquidity class. |

Observed print:

\[
y^{\mathrm{obs}}_{i,t} = y^\star_{i,t} + \varepsilon_{i,t},\qquad
\varepsilon_{i,t}\sim\mathcal N(0,\sigma_{c(i)}^2)
\]

with \(\sigma_c\) increasing in illiquidity class.

## Trade arrival and NSDL calibration

Each bond is assigned an **illiquidity class** whose population shares match the
published *days traded per bond* table in `docs/data_quality.md` §6
(1 / 2 / 3–5 / 6–10 / 11–20 / 21+ over a 31-day window).

For class \(c\) with target mean days-traded \(d_c\) over a window of \(T\) days the
daily Poisson intensity is

\[
\lambda_c = -\log\bigl(1 - \min(d_c/T,\,0.999)\bigr).
\]

Rating and issue-size multipliers tilt \(\lambda\) within a class (better rating /
larger size → more prints) without breaking the marginal days-traded distribution.
Conditional on a trade day, `num_trades` is drawn from a Negative-Binomial (Gamma–
Poisson) so the *trades-per-bond* distribution keeps the heavy right tail seen in
NSDL (median 8, mean ~98, p90 ~151).

Constants live in `yubi_valuation.synthetic.calibrate`. When a real `trades`
frame is available, `empirical_trade_distribution` recomputes the same quantiles;
`summarise_match` writes the side-by-side calibration check used by the stress suite.

## Stress scenarios

Implemented in `yubi_valuation.synthetic.stress` and reported in
`reports/benchmarks.md` (single stress source):

1. **baseline** — calibrated quiet market; calibration-error reference.
2. **rate_shock** — parallel +100 bp mid-window; watch coverage drop and ACI recovery.
3. **rating_downgrade** — a subset of bonds cut by two notches mid-window.
4. **new_issuer** — bonds of an issuer never seen in training appear late.
5. **stale_90d** — one bond prints once 90 calendar days *before* the window, stays
   silent until late in the window, then resumes (same gap, without a 100-day sim).
6. **liquidity_crunch** — arrival intensity ×0.2 after mid-window (~80% fewer prints).
7. **adversarial** — fat-finger yields and wash-trade clusters injected into TRAIN.

Every scenario is scored with the library's anchored residual GBM + Mondrian + ACI
path, against `true_fair_yield_pct`.

## Reproducing the report

```text
make bench
# or: python -m yubi_valuation bench
```

writes / refreshes the SYNTHETIC stress block inside `reports/benchmarks.md`.
Tests under `tests/synthetic/` and `tests/stress/` use smaller worlds
(`quick=True`) and assert invariants, not brittle point estimates.
