r"""Build the as-of valuation panel: one row per (bond, valuation date, segment).

For a row valued on date :math:`t`, every feature uses only information available at the
close of :math:`t-1` (trades with ``trade_date < t``). The target is the traded yield in
percent on day :math:`t` itself (OTC reported yield; capital-market rows have no reported
yield and the target is NaN).

``yield_tier`` is A when the bond has a usable as-of coupon-frequency history that fits the
reconciled convention (median gap ≤ 5 bps on prints before :math:`t`), else B. That is an
as-of label, not the full-sample capital trust tier.

``segment`` is the venue of the row being valued.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.eval.frequency import FrequencyEvidence, build_evidence, infer_frequency_asof
from yubi_valuation.eval.reconcile import (
    RECONCILE_TOL_BPS,
    Candidate,
    make_candidate,
)
from yubi_valuation.features.asof import require_as_of
from yubi_valuation.features.credit import credit_features
from yubi_valuation.features.history import own_history_features
from yubi_valuation.features.liquidity import liquidity_score
from yubi_valuation.features.market import (
    BENCHMARK_AAA_CURVE,
    daily_high_grade_curve,
    load_gsec,
    market_features,
)
from yubi_valuation.features.peers import peer_features
from yubi_valuation.features.static import static_features
from yubi_valuation.pricing import Compounding, DayCount, TimeBasis

DEFAULT_CANDIDATE = make_candidate(
    DayCount.ACT_365F, Compounding.ANNUAL, TimeBasis.DAY_COUNT, True, 0
)


def _default_rows(trades: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """One panel seed row per supported trade print."""
    supported = master.loc[master["is_supported"].astype(bool), "isin"]
    rows = trades[trades["isin"].isin(set(supported))].copy()
    rows["trade_date"] = pd.to_datetime(rows["trade_date"])
    return rows


def _yield_tier_asof(
    isins: pd.Series,
    as_of: pd.Timestamp,
    evidence: FrequencyEvidence,
) -> pd.Series:
    inferred = infer_frequency_asof(evidence, as_of, isins.unique())
    best = isins.map(inferred["best_gap_bps"])
    own = isins.map(inferred["source"]) == "own_history"
    tier = np.where(own & (best <= RECONCILE_TOL_BPS), "A", "B")
    return pd.Series(tier, index=isins.index, dtype="string")


def features_for_date(
    isins: pd.Series,
    segments: pd.Series,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    curve: pd.DataFrame,
    factor: pd.Series,
    evidence: FrequencyEvidence,
    gsec: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All features for the given ISINs valued at ``as_of`` (no target column)."""
    t = require_as_of(as_of)
    static = static_features(isins, master, t)
    hist = own_history_features(isins, trades, t)
    credit = credit_features(isins, trades, master, curve, t)
    peers = peer_features(isins, trades, master, t, last_yield_pct=hist["last_yield_pct"])
    market = market_features(isins, master, curve, factor, t, gsec=gsec)
    # market also returns residual_tenor / tenor_bucket; prefer static's copies.
    market = market.drop(columns=["residual_tenor_years", "tenor_bucket"], errors="ignore")

    freq = infer_frequency_asof(evidence, t, isins.unique())
    frequency = isins.map(freq["frequency"]).astype("Int64")
    wider = isins.map(freq["wider_uncertainty"]).astype(bool)

    out = pd.concat(
        [
            static.reset_index(drop=True),
            hist.reset_index(drop=True),
            credit.reset_index(drop=True),
            peers.reset_index(drop=True),
            market.reset_index(drop=True),
        ],
        axis=1,
    )
    out.index = isins.index
    out["segment"] = segments.astype("string").to_numpy()
    out["yield_tier"] = _yield_tier_asof(isins, t, evidence).to_numpy()
    out["coupon_frequency"] = frequency.to_numpy()
    out["wider_uncertainty"] = wider.to_numpy()
    out["liquidity_score"] = liquidity_score(
        hist["days_since_last_trade"],
        hist["n_trades_20d"],
        hist["last_trade_size"],
        hist["never_traded"],
    ).to_numpy()
    out["spread_to_benchmark_bps"] = (
        hist["last_yield_pct"].to_numpy(dtype=float)
        - out["benchmark_yield_pct"].to_numpy(dtype=float)
    ) * 100.0
    if gsec is None:
        # Reinforce the documentation flag when no G-sec file was supplied.
        out["benchmark_source"] = BENCHMARK_AAA_CURVE
    out["as_of"] = t
    out["valuation_date"] = t
    return out


def build_panel(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    *,
    rows: pd.DataFrame | None = None,
    valuation_dates: Sequence[pd.Timestamp | str] | None = None,
    gsec_path: Path | None = None,
    candidate: Candidate = DEFAULT_CANDIDATE,
) -> pd.DataFrame:
    """Build the as-of panel with features and the traded-yield target.

    Args:
        trades: Loader ``trades`` table.
        master: Loader ``bond_master`` table.
        rows: Optional seed rows with at least ``isin``, ``trade_date``, ``segment``. Defaults
            to every supported trade print. The target is taken from these rows' ``yield`` when
            ``yield_is_reported``, else NaN.
        valuation_dates: Optional subset of valuation dates; default = all dates in ``rows``.
        gsec_path: Optional G-sec CSV; default ``data/external/gsec.csv`` if present.
        candidate: Pricing convention used to build frequency evidence for ``yield_tier``.

    Returns:
        One row per seed row, with feature columns, ``target_yield_pct``, and ``as_of`` =
        the valuation date (features saw only dates strictly before it).
    """
    seed = rows if rows is not None else _default_rows(trades, master)
    seed = seed.copy()
    seed["trade_date"] = pd.to_datetime(seed["trade_date"])
    if valuation_dates is not None:
        keep = {pd.Timestamp(d).normalize() for d in valuation_dates}
        seed = seed[seed["trade_date"].isin(keep)]
    gsec = load_gsec(gsec_path)
    # Curve / factor from the full trades table; feature functions still cut at as_of, and
    # the leakage test rebuilds from truncated trades end-to-end.
    curve, factor = daily_high_grade_curve(trades, master)
    from yubi_valuation.eval.reconcile import prepare_otc

    otc = prepare_otc(trades, master)
    evidence = build_evidence(otc, candidate)

    pieces: list[pd.DataFrame] = []
    for day, part in seed.groupby("trade_date", sort=True):
        t = pd.Timestamp(day).normalize()
        feats = features_for_date(
            part["isin"].astype(str).reset_index(drop=True),
            part["segment"].astype(str).reset_index(drop=True),
            trades,
            master,
            t,
            curve=curve,
            factor=factor,
            evidence=evidence,
            gsec=gsec,
        )
        target = part["yield"].astype(float).to_numpy() if "yield" in part.columns else np.nan
        if "yield_is_reported" in part.columns:
            reported = part["yield_is_reported"].astype(bool).to_numpy()
            target = np.where(reported, target, np.nan)
        feats = feats.copy()
        feats["target_yield_pct"] = target
        # Align auxiliary identifiers from the seed row.
        feats["exchange"] = (
            part["exchange"].astype(str).to_numpy() if "exchange" in part.columns else ""
        )
        feats["num_trades"] = (
            part["num_trades"].astype(float).to_numpy() if "num_trades" in part.columns else np.nan
        )
        pieces.append(feats)
    if not pieces:
        return pd.DataFrame()
    panel = pd.concat(pieces, ignore_index=True)
    # Drop duplicate tenor_bucket if static and anything else collided — keep first.
    panel = panel.loc[:, ~panel.columns.duplicated()]
    return panel


def feature_columns(panel: pd.DataFrame) -> list[str]:
    """Names of feature columns (everything except identifiers and the target)."""
    skip = {
        "isin",
        "as_of",
        "valuation_date",
        "target_yield_pct",
        "exchange",
        "num_trades",
        "credit_feature_note",
        "issuer_key",
        "benchmark_source",
    }
    return [c for c in panel.columns if c not in skip]


def assert_as_of_invariant(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    isins: Iterable[str],
    *,
    atol: float = 1e-9,
) -> None:
    """Raise ``AssertionError`` if truncating trades at ``as_of`` changes any feature.

    Used by the leakage tests; also callable as a runtime check.
    """
    t = require_as_of(as_of)
    isin_list = list(isins)
    if not isin_list:
        return
    index = pd.RangeIndex(len(isin_list))
    isin_s = pd.Series(isin_list, index=index)
    seg = pd.Series(["otc"] * len(isin_list), index=index)

    def once(frame: pd.DataFrame) -> pd.DataFrame:
        curve, factor = daily_high_grade_curve(frame, master)
        from yubi_valuation.eval.reconcile import prepare_otc

        evidence = build_evidence(prepare_otc(frame, master), DEFAULT_CANDIDATE)
        return features_for_date(
            isin_s, seg, frame, master, t, curve=curve, factor=factor, evidence=evidence
        )

    full = once(trades)
    truncated = once(trades[pd.to_datetime(trades["trade_date"]) < t])
    cols = feature_columns(full)
    for col in cols:
        a, b = full[col], truncated[col]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            if not np.allclose(
                a.to_numpy(dtype=float, na_value=np.nan),
                b.to_numpy(dtype=float, na_value=np.nan),
                atol=atol,
                rtol=0.0,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"feature {col!r} changed after deleting rows on/after {t.date()}"
                )
        else:
            a_fill = a.fillna("__NA__").astype(str)
            b_fill = b.fillna("__NA__").astype(str)
            if not a_fill.equals(b_fill):
                raise AssertionError(
                    f"feature {col!r} changed after deleting rows on/after {t.date()}"
                )
