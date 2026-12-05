r"""Public valuation engine: instruments in, :class:`ValuationResult` out.

Typical use::

    from yubi_valuation.engine import ValuationEngine

    engine = ValuationEngine.from_processed("data/processed")
    result = engine.value("INE123A07019", "2026-11-30", confidence=0.90)
    batch = engine.value_batch(["INE123A07019", "INE456A07027"], "2026-11-30")

``value`` and ``value_batch`` never return a silent NaN: every failure is either a typed
:class:`~yubi_valuation.engine.errors.EngineError` or a result with ``status=ABSTAIN`` and
a :class:`~yubi_valuation.engine.types.ReasonCode`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from yubi_valuation.data.loader import read_bond_master, read_trades
from yubi_valuation.data.parse import clean_isin, isin_check_digit_ok
from yubi_valuation.data.schema import ISIN_PATTERN
from yubi_valuation.engine.errors import (
    AsOfBeforeTrainingError,
    ConfidenceError,
    EmptyHistoryError,
    MalformedIsinError,
    UnknownIsinError,
)
from yubi_valuation.engine.explain import (
    build_explanation,
    build_explanations_batch,
    last_prints_asof,
)
from yubi_valuation.engine.policy import DEFAULT_POLICY, AbstentionPolicy, decide_status
from yubi_valuation.engine.types import (
    Explanation,
    ReasonCode,
    ValuationResult,
    ValuationStatus,
)
from yubi_valuation.eval.frequency import FrequencyEvidence, build_evidence
from yubi_valuation.eval.harness import prepare_panel
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.metrics import liquidity_bucket
from yubi_valuation.eval.model_fit import (
    CalibratedModel,
    design_defaults,
    fit_and_calibrate,
    prepare_otc_panel,
)
from yubi_valuation.eval.reconcile import prepare_otc
from yubi_valuation.eval.regimes import REGIME_STALE
from yubi_valuation.eval.rolling_origin import scale_sigma
from yubi_valuation.features.asof import history_before, require_as_of
from yubi_valuation.features.market import daily_high_grade_curve
from yubi_valuation.features.panel import DEFAULT_CANDIDATE, features_for_date
from yubi_valuation.models.anchor import COLS, attach_anchors, carry_anchor
from yubi_valuation.models.gbm import predict_with_anchors
from yubi_valuation.pricing import Bond, accrued_interest, dirty_from_clean, price_from_yield
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar
from yubi_valuation.uncertainty.adaptive import apply_aci_path, init_aci
from yubi_valuation.uncertainty.mondrian import mondrian_key, predict_mondrian
from yubi_valuation.uncertainty.rolling import apply_rolling_path

_BPS = 100.0


def _resolve_isin(bond_or_isin: Any) -> str:
    """Accept an ISIN string or an object with an ``isin`` attribute."""
    if hasattr(bond_or_isin, "isin") and not isinstance(bond_or_isin, str):
        raw = bond_or_isin.isin
        text = str(raw() if callable(raw) else raw).strip().upper()
    else:
        text = str(bond_or_isin).strip().upper()
    if not text:
        raise MalformedIsinError("ISIN is empty")
    if not ISIN_PATTERN.match(text):
        raise MalformedIsinError(
            f"{text!r} is not a 12-character Indian ISIN (IN + 9 alphanumerics + check digit)"
        )
    if not isin_check_digit_ok(text):
        raise MalformedIsinError(f"{text!r} fails the ISO 6166 check digit")
    cleaned = clean_isin(text)
    if cleaned is None:
        raise MalformedIsinError(f"{text!r} is not a valid ISIN")
    return cleaned


def _check_confidence(confidence: float) -> float:
    value = float(confidence)
    if not (0.0 < value < 1.0) or not np.isfinite(value):
        raise ConfidenceError(f"confidence must be in (0, 1), got {confidence!r}")
    return value


def _to_date(ts: pd.Timestamp) -> dt.date:
    return dt.date.fromisoformat(pd.Timestamp(ts).strftime("%Y-%m-%d"))


class ValuationEngine:
    """Fitted model + market data for as-of valuation of Indian corporate bonds."""

    def __init__(
        self,
        trades: pd.DataFrame,
        master: pd.DataFrame,
        fitted: CalibratedModel,
        *,
        train_days: tuple[pd.Timestamp, ...],
        calendar: HolidayCalendar | None = None,
        policy: AbstentionPolicy = DEFAULT_POLICY,
        curve: pd.DataFrame | None = None,
        factor: pd.Series | None = None,
        evidence: FrequencyEvidence | None = None,
        conformal_method: str = "mondrian",
        gamma: float = 0.05,
        window_days: int = 5,
    ) -> None:
        """Bind market data and a fitted STALE-regime model.

        Args:
            trades: Loader ``trades`` table.
            master: Loader ``bond_master`` table.
            fitted: Calibrated point + conformal model for the STALE regime.
            train_days: Trading days the point model was fitted on (for as-of guards).
            calendar: Holiday calendar used to roll non-business ``as_of`` dates.
            policy: Abstention / low-confidence thresholds.
            curve: Optional pre-built high-grade curve.
            factor: Optional pre-built market-factor series.
            evidence: Optional coupon-frequency evidence table.
            conformal_method: ``mondrian`` (default), ``aci`` or ``rolling``.
            gamma: ACI step size when ``conformal_method`` is ``aci``.
            window_days: Rolling window when ``conformal_method`` is ``rolling``.
        """
        self.trades = trades.copy()
        self.trades["trade_date"] = pd.to_datetime(self.trades["trade_date"])
        self.master = master.copy()
        self.master["maturity_date"] = pd.to_datetime(self.master["maturity_date"])
        if "issue_date" in self.master.columns:
            self.master["issue_date"] = pd.to_datetime(self.master["issue_date"])
        self.fitted = fitted
        self.train_days = tuple(sorted(pd.Timestamp(d).normalize() for d in train_days))
        self.calendar = calendar if calendar is not None else HolidayCalendar.india_stub()
        self.policy = policy
        self.conformal_method = conformal_method
        self.gamma = gamma
        self.window_days = window_days
        if curve is None or factor is None:
            built_curve, built_factor = daily_high_grade_curve(self.trades, self.master)
            self.curve = built_curve if curve is None else curve
            self.factor = built_factor if factor is None else factor
        else:
            self.curve = curve
            self.factor = factor
        self.evidence = (
            evidence
            if evidence is not None
            else build_evidence(prepare_otc(self.trades, self.master), DEFAULT_CANDIDATE)
        )
        self._master_by_isin = self.master.set_index("isin")
        self._last_prints_cache: dict[pd.Timestamp, pd.DataFrame] = {}
        # (as_of_normalised, segment) -> feature frame indexed by ISIN
        self._feature_day_cache: dict[tuple[pd.Timestamp, str], pd.DataFrame] = {}

    def _last_prints(self, as_of: pd.Timestamp) -> pd.DataFrame:
        """Cached last OTC prints strictly before ``as_of`` (shared by explanations)."""
        key = pd.Timestamp(as_of).normalize()
        cached = self._last_prints_cache.get(key)
        if cached is None:
            cached = last_prints_asof(self.trades, self.master, key)
            self._last_prints_cache[key] = cached
        return cached

    @classmethod
    def from_processed(
        cls,
        processed: Path | str,
        *,
        policy: AbstentionPolicy = DEFAULT_POLICY,
        calendar: HolidayCalendar | None = None,
        n_test: int = 5,
        n_calibration: int = 5,
        use_design_search: bool = False,
    ) -> ValuationEngine:
        """Load processed trades/master and fit the STALE-regime model on pre-test days.

        Design search is skipped by default (``design_defaults``) so a cold start stays
        fast; pass ``use_design_search=True`` for the full pre-test search.
        """
        root = Path(processed)
        trades = read_trades(root / "trades.csv")
        master = read_bond_master(root / "bond_master.csv")
        from yubi_valuation.features.panel import build_panel

        panel = build_panel(trades, master)
        frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
        with allow_folds("train", "calibration"):
            pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
            design = None if use_design_search else design_defaults()
            bundle = fit_and_calibrate(pre, split, frozenset(), design=design)
        method = bundle.design.conformal_method if bundle.design else "mondrian"
        return cls(
            trades,
            master,
            bundle.by_regime[REGIME_STALE],
            train_days=split.train_days,
            calendar=calendar,
            policy=policy,
            conformal_method=method,
            gamma=bundle.design.gamma,
            window_days=bundle.design.window_days,
        )

    @classmethod
    def from_fit(
        cls,
        trades: pd.DataFrame,
        master: pd.DataFrame,
        fitted: CalibratedModel,
        train_days: Sequence[pd.Timestamp],
        **kwargs: Any,
    ) -> ValuationEngine:
        """Build an engine around an already-fitted :class:`CalibratedModel` (tests)."""
        return cls(trades, master, fitted, train_days=tuple(train_days), **kwargs)

    def resolve_as_of(
        self, as_of: pd.Timestamp | str | dt.date
    ) -> tuple[pd.Timestamp, list[str]]:
        """Normalise ``as_of``; roll weekends/holidays back to the previous business day."""
        requested = require_as_of(as_of)
        warnings: list[str] = []
        open_flags = np.atleast_1d(self.calendar.is_business_day(requested.date()))
        if bool(open_flags[0]):
            effective = requested
        else:
            adjusted = np.atleast_1d(
                self.calendar.adjust(requested.date(), BusinessDayConvention.PRECEDING)
            )
            effective = pd.Timestamp(adjusted[0]).normalize()
            warnings.append(
                f"as_of {requested.date().isoformat()} is a weekend or holiday; "
                f"rolled back to the last trading day {effective.date().isoformat()}."
            )
        if self.train_days and effective < self.train_days[0]:
            raise AsOfBeforeTrainingError(
                f"as_of {effective.date().isoformat()} is before the first training day "
                f"{self.train_days[0].date().isoformat()}"
            )
        if history_before(self.trades, effective).empty:
            raise EmptyHistoryError(
                f"no trades strictly before {effective.date().isoformat()}"
            )
        return effective, warnings

    def _require_known(self, isin: str) -> pd.Series:
        if isin not in self._master_by_isin.index:
            raise UnknownIsinError(f"ISIN {isin} is not in the bond master")
        return self._master_by_isin.loc[isin]

    def _build_feature_day(
        self, isins: Sequence[str], as_of: pd.Timestamp, *, segment: str = "otc"
    ) -> pd.DataFrame:
        """Compute anchored feature rows for unique ``isins`` (indexed by ISIN)."""
        unique = list(dict.fromkeys(str(i) for i in isins))
        index = pd.RangeIndex(len(unique))
        isin_s = pd.Series(unique, index=index, dtype=str)
        seg = pd.Series([segment] * len(unique), index=index, dtype=str)
        feats = features_for_date(
            isin_s,
            seg,
            self.trades,
            self.master,
            as_of,
            curve=self.curve,
            factor=self.factor,
            evidence=self.evidence,
        )
        feats = prepare_panel(feats)
        factor_by_day = self.factor.copy()
        factor_by_day.index = pd.to_datetime(factor_by_day.index)
        feats[COLS.carry] = carry_anchor(feats, daily_factor=factor_by_day)
        feats = attach_anchors(feats, self.fitted.gbm.baseline)
        feats["liquidity_bucket"] = liquidity_bucket(feats["liquidity_score"])
        feats = feats.copy()
        feats.index = pd.Index(unique, name="isin")
        return feats

    def _feature_frame(
        self, isins: Sequence[str], as_of: pd.Timestamp, *, segment: str = "otc"
    ) -> pd.DataFrame:
        """As-of feature rows for ``isins`` (one row each), with liquidity / carry / anchors.

        Feature rows for a given ``(as_of, segment)`` are memoised by ISIN so repeated
        singles and duplicate batch entries reuse the same peer aggregates.
        """
        day = pd.Timestamp(as_of).normalize()
        cache_key = (day, segment)
        cached = self._feature_day_cache.get(cache_key)
        needed = [str(i) for i in isins]
        missing = [i for i in dict.fromkeys(needed) if cached is None or i not in cached.index]
        if missing:
            built = self._build_feature_day(missing, as_of, segment=segment)
            cached = built if cached is None else pd.concat([cached, built], axis=0)
            # Drop accidental duplicate ISIN rows if any.
            cached = cached[~cached.index.duplicated(keep="last")]
            self._feature_day_cache[cache_key] = cached
        assert cached is not None
        # Preserve request order (including duplicates) with a fresh RangeIndex.
        ordered = cached.loc[needed].copy()
        ordered.index = pd.RangeIndex(len(ordered))
        return ordered

    def _intervals(
        self,
        frame: pd.DataFrame,
        y_hat: pd.Series,
        sigma: pd.Series,
        *,
        alpha: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        keys = mondrian_key(frame["liquidity_bucket"], frame["rating_band"], frame["segment"])
        if self.conformal_method == "rolling":
            lo, hi, _ = apply_rolling_path(
                list(self.fitted.score_history),
                frame["valuation_date"],
                y_hat,
                sigma,
                keys,
                y_true=None,
                window_days=self.window_days,
                alpha=alpha,
                update_with_labels=False,
            )
            return lo, hi
        if self.conformal_method == "aci":
            # No same-day labels: one Mondrian step at the target alpha (ACI state unused).
            lo, hi, _ = apply_aci_path(
                self.fitted.conformal,
                y_hat,
                sigma,
                keys,
                pd.Series(np.nan, index=frame.index),
                days=frame["valuation_date"],
                state=init_aci(alpha=alpha, gamma=self.gamma),
                alpha=alpha,
                gamma=self.gamma,
            )
            return lo, hi
        interval, _ = predict_mondrian(
            self.fitted.conformal, y_hat, sigma, keys, alpha=alpha
        )
        return interval.lower, interval.upper

    def _price_bundle(
        self,
        isin: str,
        as_of: pd.Timestamp,
        yield_pct: float,
        y_lo: float | None,
        y_hi: float | None,
        coupon_frequency: int,
    ) -> tuple[float | None, float | None, float | None, tuple[float | None, float | None]]:
        """Clean, dirty, accrued and clean-price interval for one bond."""
        info = self._master_by_isin.loc[isin]
        mat = pd.Timestamp(info["maturity_date"]).date()
        settle = _to_date(as_of)
        if mat <= settle:
            return None, None, None, (None, None)
        coupon = float(info["coupon_pct"]) / 100.0
        freq = max(int(coupon_frequency), 1)
        bond = Bond(maturity=mat, coupon=coupon, frequency=freq)
        try:
            clean = price_from_yield(bond, yield_pct / 100.0, settle, clean=True)
            dirty = dirty_from_clean(bond, clean, settle)
            ai = accrued_interest(bond, settle)
        except Exception:
            return None, None, None, (None, None)
        p_lo = p_hi = None
        if y_lo is not None and y_hi is not None and np.isfinite(y_lo) and np.isfinite(y_hi):
            try:
                p_at_hi = price_from_yield(bond, y_hi / 100.0, settle, clean=True)
                p_at_lo = price_from_yield(bond, y_lo / 100.0, settle, clean=True)
                p_lo, p_hi = float(p_at_hi), float(p_at_lo)
            except Exception:
                p_lo = p_hi = None
        return float(clean), float(dirty), float(ai), (p_lo, p_hi)

    def _one_result(
        self,
        isin: str,
        requested_as_of: str,
        effective: pd.Timestamp,
        roll_warnings: list[str],
        confidence: float,
        feats: pd.DataFrame,
        y_hat: float,
        y_lo: float,
        y_hi: float,
        explanation: Explanation | None,
    ) -> ValuationResult:
        row = feats.iloc[0]
        info = self._master_by_isin.loc[isin]
        unsupported = not bool(info.get("is_supported", True))
        unsupported_reason = str(info.get("unsupported_reason") or "")
        mat = pd.Timestamp(info["maturity_date"])
        days_to_mat_years = (mat - effective).days / 365.0
        peer_count = float(row.get("peer_count_5d", 0.0))
        never = bool(int(row.get("never_traded", 1)))
        raw_since = float(row.get("days_since_last_trade", np.nan))
        days_since = None if never or not np.isfinite(raw_since) else raw_since
        width = (
            float((y_hi - y_lo) * _BPS)
            if np.isfinite(y_lo) and np.isfinite(y_hi)
            else None
        )
        status, reason, policy_warnings = decide_status(
            unsupported=unsupported,
            unsupported_reason=unsupported_reason,
            peer_count=peer_count,
            days_to_maturity=days_to_mat_years,
            days_since_last_trade=days_since,
            never_traded=never,
            width_bps=width,
            policy=self.policy,
        )
        warnings = [*roll_warnings, *policy_warnings]
        liq = str(row.get("liquidity_bucket", "unknown"))

        early_abstain = {
            ReasonCode.UNSUPPORTED_INSTRUMENT,
            ReasonCode.PAST_MATURITY,
            ReasonCode.NEAR_MATURITY,
            ReasonCode.INSUFFICIENT_PEERS,
        }
        if status is ValuationStatus.ABSTAIN and reason in early_abstain:
            return ValuationResult(
                isin=isin,
                as_of=requested_as_of,
                as_of_effective=effective.date().isoformat(),
                confidence_level=confidence,
                status=status,
                fair_yield_pct=None,
                fair_price_clean=None,
                fair_price_dirty=None,
                accrued=None,
                yield_interval=(None, None),
                price_interval=(None, None),
                interval_width_bps=None,
                liquidity_bucket=liq,
                reason_code=reason,
                explanation=None,
                warnings=tuple(warnings),
            )

        freq = int(row["coupon_frequency"]) if pd.notna(row.get("coupon_frequency")) else 1
        y_lo_f = float(y_lo) if np.isfinite(y_lo) else None
        y_hi_f = float(y_hi) if np.isfinite(y_hi) else None
        clean, dirty, ai, price_iv = self._price_bundle(
            isin, effective, float(y_hat), y_lo_f, y_hi_f, freq
        )
        if clean is None:
            return ValuationResult(
                isin=isin,
                as_of=requested_as_of,
                as_of_effective=effective.date().isoformat(),
                confidence_level=confidence,
                status=ValuationStatus.ABSTAIN,
                fair_yield_pct=None,
                fair_price_clean=None,
                fair_price_dirty=None,
                accrued=None,
                yield_interval=(None, None),
                price_interval=(None, None),
                interval_width_bps=None,
                liquidity_bucket=liq,
                reason_code=ReasonCode.PRICING_FAILED,
                explanation=None,
                warnings=tuple(
                    [*warnings, "Pricing core could not form a clean price for this schedule."]
                ),
            )

        return ValuationResult(
            isin=isin,
            as_of=requested_as_of,
            as_of_effective=effective.date().isoformat(),
            confidence_level=confidence,
            status=status,
            fair_yield_pct=float(y_hat),
            fair_price_clean=clean,
            fair_price_dirty=dirty,
            accrued=ai,
            yield_interval=(y_lo_f, y_hi_f),
            price_interval=price_iv,
            interval_width_bps=width,
            liquidity_bucket=liq,
            reason_code=reason,
            explanation=explanation,
            warnings=tuple(warnings),
            meta={
                "anchor_type": str(row.get("anchor_type", "")),
                "peer_count_5d": peer_count,
                "days_since_last_trade": days_since,
            },
        )

    def value(
        self,
        bond_or_isin: Any,
        as_of: pd.Timestamp | str | dt.date,
        confidence: float = 0.90,
    ) -> ValuationResult:
        """Value one bond as of ``as_of`` at the given confidence level."""
        isin = _resolve_isin(bond_or_isin)
        conf = _check_confidence(confidence)
        self._require_known(isin)
        requested = require_as_of(as_of).date().isoformat()
        effective, roll_warnings = self.resolve_as_of(as_of)
        alpha = 1.0 - conf

        feats = self._feature_frame([isin], effective)
        y_hat_s, sigma_s, anchored = predict_with_anchors(self.fitted.gbm, feats)
        sigma_s = scale_sigma(feats, sigma_s)
        lo, hi = self._intervals(feats, y_hat_s, sigma_s, alpha=alpha)
        explanation = build_explanation(
            self.fitted.gbm,
            anchored,
            self.trades,
            self.master,
            effective,
            last_prints=self._last_prints(effective),
        )
        return self._one_result(
            isin,
            requested,
            effective,
            roll_warnings,
            conf,
            feats,
            float(y_hat_s.iloc[0]),
            float(lo[0]),
            float(hi[0]),
            explanation,
        )

    def value_batch(
        self,
        bonds_or_isins: Sequence[Any],
        as_of: pd.Timestamp | str | dt.date,
        confidence: float = 0.90,
    ) -> list[ValuationResult]:
        """Value many bonds on one as-of date (shared feature / predict path).

        Malformed or unknown ISINs raise :class:`~yubi_valuation.engine.errors.EngineError`
        before any prediction, so a bad input does not silently disappear from the batch.
        """
        conf = _check_confidence(confidence)
        requested = require_as_of(as_of).date().isoformat()
        effective, roll_warnings = self.resolve_as_of(as_of)
        alpha = 1.0 - conf

        isins = [_resolve_isin(x) for x in bonds_or_isins]
        for isin in isins:
            self._require_known(isin)
        if not isins:
            return []

        # Predict once per distinct ISIN, then expand to request order (same as_of).
        unique = list(dict.fromkeys(isins))
        feats_u = self._feature_frame(unique, effective)
        y_hat_u, sigma_u, anchored_u = predict_with_anchors(self.fitted.gbm, feats_u)
        sigma_u = scale_sigma(feats_u, sigma_u)
        lo_u, hi_u = self._intervals(feats_u, y_hat_u, sigma_u, alpha=alpha)
        explanations_u = build_explanations_batch(
            self.fitted.gbm, anchored_u, self.trades, self.master, effective
        )
        by_isin: dict[str, ValuationResult] = {}
        for i, u in enumerate(unique):
            by_isin[u] = self._one_result(
                u,
                requested,
                effective,
                list(roll_warnings),
                conf,
                feats_u.iloc[[i]],
                float(y_hat_u.iloc[i]),
                float(lo_u[i]),
                float(hi_u[i]),
                explanations_u[i],
            )
        return [by_isin[isin] for isin in isins]


def value(
    bond_or_isin: Any,
    as_of: pd.Timestamp | str | dt.date,
    confidence: float = 0.90,
    *,
    engine: ValuationEngine,
) -> ValuationResult:
    """Module-level wrapper around :meth:`ValuationEngine.value`."""
    return engine.value(bond_or_isin, as_of, confidence=confidence)


def value_batch(
    bonds_or_isins: Sequence[Any],
    as_of: pd.Timestamp | str | dt.date,
    confidence: float = 0.90,
    *,
    engine: ValuationEngine,
) -> list[ValuationResult]:
    """Module-level wrapper around :meth:`ValuationEngine.value_batch`."""
    return engine.value_batch(bonds_or_isins, as_of, confidence=confidence)
