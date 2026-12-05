r"""Simulate an Indian corporate-bond market with known true fair yields.

Public entry point: :func:`simulate_market`. Returns a :class:`SyntheticWorld` whose
``fair_yields`` table is the ground truth used for calibration-error measurement.
Observed trade yields equal truth plus microstructure noise (and optional adversarial
contamination).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from yubi_valuation.synthetic.arrival import (
    ArrivalConfig,
    daily_intensity,
    draw_num_trades_on_active_day,
    microstructure_noise,
)
from yubi_valuation.synthetic.calibrate import (
    ArrivalCalibration,
    assign_illiquidity_classes,
    default_nsdl_calibration,
)
from yubi_valuation.synthetic.curve import (
    DEFAULT_LAMBDA,
    NelsonSiegelParams,
    factor_frame,
    random_walk_factors,
)
from yubi_valuation.synthetic.spreads import (
    SpreadConfig,
    fair_yield_pct,
    issuer_effects,
    stress_path,
)
from yubi_valuation.synthetic.universe import UniverseConfig, build_universe, make_isin

ScenarioName = Literal[
    "baseline",
    "rate_shock",
    "rating_downgrade",
    "new_issuer",
    "stale_90d",
    "liquidity_crunch",
    "adversarial",
]


@dataclass(frozen=True)
class ScenarioSpec:
    """Named stress overlay applied during simulation."""

    name: ScenarioName = "baseline"
    # Parallel +100 bp level shock mid-window.
    rate_shock_bp: float = 100.0
    rate_shock_frac: float = 0.5
    # Share of bonds downgraded by ``downgrade_notches``.
    downgrade_share: float = 0.15
    downgrade_notches: int = 2
    downgrade_frac: float = 0.5
    # New issuer appears only after this fraction of the window.
    new_issuer_frac: float = 0.7
    new_issuer_bonds: int = 4
    # Bond held silent for this many calendar days before the test window.
    stale_silence_days: int = 90
    # Multiply arrival intensity by this after the crunch starts.
    crunch_factor: float = 0.2
    crunch_frac: float = 0.5
    # Adversarial contamination of TRAIN-window prints.
    fat_finger_share: float = 0.02
    fat_finger_bp: float = 500.0
    wash_cluster_size: int = 8
    wash_cluster_count: int = 3


@dataclass
class SyntheticWorld:
    """Complete simulated market: master, trades, daily truth, factor paths."""

    master: pd.DataFrame
    trades: pd.DataFrame
    fair_yields: pd.DataFrame
    factors: pd.DataFrame
    stress: pd.Series
    illiquidity_class: pd.Series
    scenario: ScenarioSpec
    calibration: ArrivalCalibration
    seed: int
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def trading_days(self) -> pd.DatetimeIndex:
        """Ordered trading calendar."""
        return pd.DatetimeIndex(pd.to_datetime(self.factors["trade_date"].unique())).sort_values()


@dataclass(frozen=True)
class SimConfig:
    """Top-level simulator knobs."""

    n_days: int = 40
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    spread: SpreadConfig = field(default_factory=SpreadConfig)
    arrival: ArrivalConfig = field(default_factory=ArrivalConfig)
    start: str = "2026-09-01"
    seed: int = 0


def _calendar(n_days: int, start: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n_days, freq="C")


def simulate_market(
    config: SimConfig | None = None,
    *,
    scenario: ScenarioSpec | None = None,
    calibration: ArrivalCalibration | None = None,
) -> SyntheticWorld:
    """Draw one seeded market realisation with known fair yields."""
    cfg = config or SimConfig()
    scen = scenario or ScenarioSpec()
    days = _calendar(cfg.n_days, cfg.start)
    n_days = len(days)
    cal = calibration or default_nsdl_calibration(window_days=n_days)

    shock_day = int(scen.rate_shock_frac * (n_days - 1)) if scen.name == "rate_shock" else None
    shock_bp = scen.rate_shock_bp if scen.name == "rate_shock" else 0.0
    path = random_walk_factors(
        n_days,
        seed=cfg.seed + 11,
        shock_day=shock_day,
        shock_bp=shock_bp,
    )
    factors = factor_frame(days, path, lam=DEFAULT_LAMBDA)
    stress = pd.Series(stress_path(n_days, seed=cfg.seed + 22, config=cfg.spread), index=days)

    uni_cfg = (
        replace(cfg.universe, start=cfg.start) if cfg.universe.start != cfg.start else cfg.universe
    )
    master = build_universe(uni_cfg, seed=cfg.seed + 33)
    classes = assign_illiquidity_classes(len(master), cal, seed=cfg.seed + 44)
    illiq = pd.Series(classes, index=master["isin"].astype(str), name="illiquidity_class")
    master = master.copy()
    master["illiquidity_class"] = classes

    n_issuers = int(master["issuer_id"].max()) + 1
    u_issuer = issuer_effects(n_issuers, seed=cfg.seed + 55, config=cfg.spread)

    # Optional: inject a brand-new issuer mid-window.
    new_isins: list[str] = []
    new_start_day = int(scen.new_issuer_frac * (n_days - 1))
    if scen.name == "new_issuer":
        master, new_isins = _append_new_issuer(
            master, illiq, cal, scen, seed=cfg.seed + 66, start=cfg.start
        )
        illiq = pd.Series(
            master["illiquidity_class"].to_numpy(),
            index=master["isin"].astype(str),
            name="illiquidity_class",
        )
        n_issuers = int(master["issuer_id"].max()) + 1
        u_issuer = issuer_effects(n_issuers, seed=cfg.seed + 55, config=cfg.spread)

    # Optional: rating downgrade schedule.
    downgrade_day = int(scen.downgrade_frac * (n_days - 1))
    downgraded: set[str] = set()
    if scen.name == "rating_downgrade":
        rng_dg = np.random.default_rng(cfg.seed + 77)
        rated = master[master["rating_notch"].notna()]["isin"].astype(str).tolist()
        k = max(1, round(scen.downgrade_share * len(rated)))
        downgraded = set(rng_dg.choice(rated, size=min(k, len(rated)), replace=False))

    # Optional: one bond with a print `stale_silence_days` *before* the window, then
    # silence until late in the window (so the gap is ~90 calendar days without a
    # 100-day simulation).
    stale_isin: str | None = None
    stale_resume_day = 0
    stale_pre_trade: dict[str, object] | None = None
    if scen.name == "stale_90d":
        candidates = master.loc[master["illiquidity_class"] >= 2, "isin"].astype(str)
        stale_isin = str(candidates.iloc[0]) if len(candidates) else str(master.iloc[0]["isin"])
        stale_resume_day = max(1, int(0.75 * (n_days - 1)))
        bond = master.loc[master["isin"] == stale_isin].iloc[0]
        pre_day = days[0] - pd.Timedelta(days=scen.stale_silence_days)
        # Fair yield at the pre-window print ≈ starting NS + spreads (no look-ahead).
        pre_ns = float(
            NelsonSiegelParams(
                float(path[0, 0]), float(path[0, 1]), float(path[0, 2]), DEFAULT_LAMBDA
            ).yield_pct(max(0.05, (pd.Timestamp(bond["maturity_date"]) - pre_day).days / 365.25))
        )
        pre_true = fair_yield_pct(
            pre_ns,
            float(bond["rating_notch"]) if np.isfinite(bond["rating_notch"]) else np.nan,
            float(u_issuer[int(bond["issuer_id"])]),
            int(bond["illiquidity_class"]),
            float(stress.iloc[0]),
            config=cfg.spread,
        )
        stale_pre_trade = {
            "isin": stale_isin,
            "trade_date": pre_day,
            "segment": "otc",
            "exchange": "NSE",
            "price": 100.0,
            "last_price": 100.0,
            "yield": pre_true,
            "yield_is_reported": True,
            "num_trades": 2.0,
            "consideration_inr": float(bond["issue_size_cr"]) * 1e5,
            "face_value_traded": 1.0e7,
            "face_value_per_bond": 1.0e6,
            "face_value_inferred": False,
            "face_value_source": "synthetic",
            "face_value_evidence": "",
            "face_value_validated": True,
            "face_value_ambiguous": False,
            "price_as_reported": 100.0,
            "is_yield_outlier": False,
            "is_price_outlier": False,
            "source_file": "synthetic",
            "true_fair_yield_pct": pre_true,
        }

    crunch_day = int(scen.crunch_frac * (n_days - 1))
    rng_trade = np.random.default_rng(cfg.seed + 88)

    fair_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []

    for t, day in enumerate(days):
        betas = NelsonSiegelParams(
            float(path[t, 0]), float(path[t, 1]), float(path[t, 2]), DEFAULT_LAMBDA
        )
        crunch = scen.crunch_factor if scen.name == "liquidity_crunch" and t >= crunch_day else 1.0
        for _, bond in master.iterrows():
            isin = str(bond["isin"])
            # New-issuer bonds do not exist (and do not trade) before their debut.
            if isin in new_isins and t < new_start_day:
                continue

            notch = float(bond["rating_notch"]) if np.isfinite(bond["rating_notch"]) else np.nan
            if (
                scen.name == "rating_downgrade"
                and isin in downgraded
                and t >= downgrade_day
                and np.isfinite(notch)
            ):
                notch = max(1.0, notch - scen.downgrade_notches)

            tenor = max(
                0.05,
                (pd.Timestamp(bond["maturity_date"]) - day).days / 365.25,
            )
            ns = float(betas.yield_pct(tenor))
            issuer_id = int(bond["issuer_id"])
            klass = int(bond["illiquidity_class"])
            y_true = fair_yield_pct(
                ns,
                notch,
                float(u_issuer[issuer_id]),
                klass,
                float(stress.iloc[t]),
                config=cfg.spread,
            )
            fair_rows.append(
                {
                    "isin": isin,
                    "trade_date": day,
                    "true_fair_yield_pct": y_true,
                    "ns_yield_pct": ns,
                    "rating_notch_asof": notch,
                    "stress": float(stress.iloc[t]),
                    "illiquidity_class": klass,
                    "residual_tenor_years": tenor,
                }
            )

            # Stale bond: no trades until resume day; force a print on the resume day.
            if stale_isin is not None and isin == stale_isin and t < stale_resume_day:
                continue

            lam = daily_intensity(
                klass,
                notch,
                float(bond["issue_size_cr"]),
                cal,
                crunch_factor=crunch,
            )
            # Bernoulli via Poisson(λ) ≥ 1, then draw heavy-tailed count.
            n_poisson = int(rng_trade.poisson(lam))
            force_stale_resume = (
                stale_isin is not None and isin == stale_isin and t == stale_resume_day
            )
            if n_poisson <= 0 and not force_stale_resume:
                continue
            n_prints = draw_num_trades_on_active_day(klass, cal, rng=rng_trade)
            noise = microstructure_noise(klass, rng=rng_trade, config=cfg.arrival)
            y_obs = y_true + noise
            trade_rows.append(
                {
                    "isin": isin,
                    "trade_date": day,
                    "segment": "otc",
                    "exchange": "NSE",
                    "price": 100.0,
                    "last_price": 100.0,
                    "yield": y_obs,
                    "yield_is_reported": True,
                    "num_trades": float(n_prints),
                    "consideration_inr": float(bond["issue_size_cr"]) * 1e5,
                    "face_value_traded": 1.0e7,
                    "face_value_per_bond": 1.0e6,
                    "face_value_inferred": False,
                    "face_value_source": "synthetic",
                    "face_value_evidence": "",
                    "face_value_validated": True,
                    "face_value_ambiguous": False,
                    "price_as_reported": 100.0,
                    "is_yield_outlier": False,
                    "is_price_outlier": False,
                    "source_file": "synthetic",
                    "true_fair_yield_pct": y_true,
                }
            )

    if stale_pre_trade is not None:
        trade_rows.insert(0, stale_pre_trade)
    trades = pd.DataFrame(trade_rows)
    fair_yields = pd.DataFrame(fair_rows)

    if scen.name == "adversarial" and not trades.empty:
        trades = _inject_adversarial(trades, scen, seed=cfg.seed + 99, n_days=n_days)

    meta: dict[str, object] = {
        "n_days": n_days,
        "n_bonds": int(master["isin"].nunique()),
        "n_trades": len(trades),
        "shock_day": shock_day,
        "downgrade_day": downgrade_day if scen.name == "rating_downgrade" else None,
        "downgraded_isins": sorted(downgraded),
        "new_isins": new_isins,
        "new_start_day": new_start_day if scen.name == "new_issuer" else None,
        "stale_isin": stale_isin,
        "stale_resume_day": stale_resume_day if scen.name == "stale_90d" else None,
        "crunch_day": crunch_day if scen.name == "liquidity_crunch" else None,
    }
    return SyntheticWorld(
        master=master,
        trades=trades,
        fair_yields=fair_yields,
        factors=factors,
        stress=stress,
        illiquidity_class=illiq,
        scenario=scen,
        calibration=cal,
        seed=cfg.seed,
        meta=meta,
    )


def _append_new_issuer(
    master: pd.DataFrame,
    illiq: pd.Series,
    cal: ArrivalCalibration,
    scen: ScenarioSpec,
    *,
    seed: int,
    start: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Add bonds of an issuer id never seen in the original book."""
    rng = np.random.default_rng(seed)
    new_issuer_id = int(master["issuer_id"].max()) + 1
    classes = assign_illiquidity_classes(scen.new_issuer_bonds, cal, seed=seed + 1)
    rows = []
    new_isins: list[str] = []
    base = pd.Timestamp(start)
    for j in range(scen.new_issuer_bonds):
        isin = make_isin(f"N{j:04d}A07")
        new_isins.append(isin)
        notch = float(rng.choice([16, 14, 12]))
        rows.append(
            {
                "isin": isin,
                "issuer": f"ISSUER {new_issuer_id:02d} LTD",
                "issuer_key": f"ISSUER {new_issuer_id:02d}",
                "issuer_id": new_issuer_id,
                "listing_status": "listed",
                "coupon_pct": 8.75,
                "maturity_date": (base + pd.Timedelta(days=4 * 365 + 15)).normalize(),
                "issue_date": (base - pd.Timedelta(days=365)).normalize(),
                "issue_size_cr": 250.0,
                "rating": "AA" if notch == 16 else ("A+" if notch == 14 else "A-"),
                "rating_notch": notch,
                "rating_source": "secondary_row",
                "is_rating_imputed": False,
                "sector": "nbfc",
                "residual_tenor_years_at_start": 4.0,
                "is_supported": True,
                "unsupported_reason": "",
                "instrument_type": "fixed_coupon",
                "seen_in": "synthetic",
                "coupon_flag": "ok",
                "coupon_is_ambiguous": False,
                "n_issue_tranches": 1,
                "issue_price": 100.0,
                "mode_of_issue": "private_placement",
                "offer_type": "fresh",
                "rating_agency": "CRISIL",
                "rating_outlook": "STABLE",
                "rating_n_agencies": 1,
                "rating_is_structured": False,
                "rating_source_date": base,
                "face_value_per_bond": 1_000_000.0,
                "face_value_source": "synthetic",
                "illiquidity_class": int(classes[j]),
            }
        )
    out = pd.concat([master, pd.DataFrame(rows)], ignore_index=True)
    _ = illiq  # original series replaced by caller
    return out, new_isins


def _inject_adversarial(
    trades: pd.DataFrame,
    scen: ScenarioSpec,
    *,
    seed: int,
    n_days: int,
) -> pd.DataFrame:
    """Fat-finger yields and wash-trade-like clusters on early (train) days."""
    rng = np.random.default_rng(seed)
    out = trades.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    days = sorted(out["trade_date"].unique())
    train_end = days[max(0, int(0.55 * (n_days - 1)))]
    train_mask = out["trade_date"] <= train_end
    train_idx = out.index[train_mask].to_numpy()
    if train_idx.size == 0:
        return out

    n_fat = max(1, round(scen.fat_finger_share * len(train_idx)))
    fat_idx = rng.choice(train_idx, size=min(n_fat, len(train_idx)), replace=False)
    sign = rng.choice(np.asarray([-1.0, 1.0]), size=len(fat_idx))
    out.loc[fat_idx, "yield"] = out.loc[fat_idx, "yield"].to_numpy(dtype=float) + sign * (
        scen.fat_finger_bp / 100.0
    )
    out.loc[fat_idx, "is_yield_outlier"] = True

    # Wash clusters: same ISIN, same day, many near-identical extreme prints.
    isins = out.loc[train_mask, "isin"].unique()
    for _ in range(scen.wash_cluster_count):
        if len(isins) == 0:
            break
        isin = str(rng.choice(isins))
        day = pd.Timestamp(rng.choice(days[: max(1, int(0.55 * len(days)))]))
        base_y = float(out.loc[out["isin"] == isin, "yield"].median())
        if not np.isfinite(base_y):
            base_y = 9.0
        wash_y = base_y + float(rng.choice([-1.0, 1.0])) * (scen.fat_finger_bp / 200.0)
        for _k in range(scen.wash_cluster_size):
            out = pd.concat(
                [
                    out,
                    pd.DataFrame(
                        [
                            {
                                **{
                                    c: out.iloc[0][c]
                                    for c in out.columns
                                    if c
                                    not in {
                                        "isin",
                                        "trade_date",
                                        "yield",
                                        "num_trades",
                                        "is_yield_outlier",
                                        "true_fair_yield_pct",
                                    }
                                },
                                "isin": isin,
                                "trade_date": day,
                                "yield": wash_y + float(rng.normal(0, 0.01)),
                                "num_trades": 1.0,
                                "is_yield_outlier": True,
                                "true_fair_yield_pct": np.nan,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
    return out.sort_values(["trade_date", "isin"]).reset_index(drop=True)
