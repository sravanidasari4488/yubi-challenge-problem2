r"""Coupon frequency inferred *as of* a valuation date, from strictly earlier data only.

The NSDL extract has no coupon frequency. It is recovered from OTC prints that report both a
price and a yield: for a print on day :math:`d` of bond :math:`b` and each candidate frequency
:math:`f \in \{1, 2, 4, 12\}` the row's absolute gap

.. math:: g_{b,d}(f) = 10^4\,\lvert \hat y_{b,d}(f) - y^\text{rep}_{b,d} \rvert

is the distance between the yield that reproduces the price at frequency :math:`f` and the
reported yield. A row's gap depends on that row alone (its price, yield, coupon and maturity),
which is what makes the as-of version exact: nothing about day :math:`d` can leak into the
inference for a valuation date :math:`t \le d`.

**As-of inference for valuation date** :math:`t`. Let :math:`H_b(t) = \{d : d < t\}` be the
bond's earlier prints (so data of day :math:`t-1` and before; nothing from :math:`t`).

1. :math:`G_b(f) = \operatorname{median}_{d \in H_b(t)}\, g_{b,d}(f)`.
2. The bond is *evidenced* if :math:`\min_f G_b(f) \le` :data:`RECONCILE_TOL_BPS`. Its
   frequency is the smallest :math:`f` with :math:`G_b(f) \le \min_f G_b + 0.5` bps.
3. Every other requested bond (never seen before :math:`t`, or seen but fitting no
   frequency) gets the **modal** frequency of the evidenced bonds at :math:`t` (ties go to the
   smaller frequency; ``DEFAULT_FREQUENCY`` if nothing is evidenced) and is flagged
   ``wider_uncertainty``: its yield error includes the cost of a possibly wrong frequency
   (measured in ``docs/pricing_reconciliation.md``: a median of 47 bps where wrong).

Static bond attributes (coupon, maturity) are known at issuance and are not look-ahead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_valuation.eval.reconcile import (
    DEFAULT_FREQUENCY,
    FREQUENCIES,
    RECONCILE_TOL_BPS,
    Candidate,
    choose_frequency,
    gap_bps,
)

SOURCE_OWN = "own_history"
SOURCE_MODAL = "modal_prior"
REASON_OWN = "own_history"
REASON_NEVER_SEEN = "never_seen"
REASON_NO_FIT = "history_does_not_fit"


@dataclass(frozen=True)
class FrequencyEvidence:
    """Row-level absolute gaps at every coupon frequency.

    Attributes:
        table: Columns ``isin``, ``trade_date`` and one column per frequency (1, 2, 4, 12)
            holding the absolute gap in bps (NaN where no yield reproduces the price).
    """

    table: pd.DataFrame


def build_evidence(otc: pd.DataFrame, cand: Candidate) -> FrequencyEvidence:
    """Compute the per-row gaps from :func:`yubi_valuation.eval.reconcile.prepare_otc` output.

    Only rows of supported bonds with a coupon and maturity can carry evidence. Rows for which
    no frequency reproduces the price are dropped. Each row's gaps depend on that row only.
    """
    usable = otc["supported"] & otc["coupon"].notna() & otc["maturity"].notna()
    rows = otc[usable].reset_index(drop=True)
    columns: dict[str, object] = {
        "isin": rows["isin"].to_numpy(),
        "trade_date": pd.to_datetime(rows["trade_date"]).to_numpy(),
    }
    for freq in FREQUENCIES:
        columns[str(freq)] = np.abs(gap_bps(rows, freq, cand))
    table = pd.DataFrame(columns)
    informative = table[[str(f) for f in FREQUENCIES]].notna().any(axis=1)
    return FrequencyEvidence(table[informative].reset_index(drop=True))


def infer_frequency_asof(
    evidence: FrequencyEvidence, asof: pd.Timestamp | str, isins: Iterable[str]
) -> pd.DataFrame:
    """Frequency for each of ``isins`` using only evidence dated strictly before ``asof``.

    Returns:
        A frame indexed by ISIN (sorted, unique) with ``frequency``, ``source``
        (``own_history`` or ``modal_prior``), ``reason`` (``own_history``, ``never_seen`` or
        ``history_does_not_fit``), ``n_history_rows``, ``best_gap_bps`` (NaN without history)
        and ``wider_uncertainty``.
    """
    cutoff = pd.Timestamp(asof).normalize()
    history = evidence.table[evidence.table["trade_date"] < cutoff]
    columns = [str(f) for f in FREQUENCIES]
    medians = history.groupby("isin")[columns].median()
    medians.columns = pd.Index(list(FREQUENCIES))
    counts = history.groupby("isin").size()

    best = medians.min(axis=1)
    evidenced = best[best <= RECONCILE_TOL_BPS].index
    own = choose_frequency(medians.loc[evidenced]) if len(evidenced) else pd.Series(dtype="int64")
    if len(own):
        shares = own.value_counts()
        modal = int(min(shares[shares == shares.max()].index))
    else:
        modal = DEFAULT_FREQUENCY

    wanted = pd.Index(sorted(set(isins)), name="isin")
    seen = wanted.isin(counts.index)
    has_own = wanted.isin(own.index)
    frequency = np.where(has_own, own.reindex(wanted).fillna(modal), modal).astype(np.int64)
    out = pd.DataFrame(
        {
            "frequency": frequency,
            "source": np.where(has_own, SOURCE_OWN, SOURCE_MODAL),
            "reason": np.select(
                [has_own, seen], [REASON_OWN, REASON_NO_FIT], default=REASON_NEVER_SEEN
            ),
            "n_history_rows": counts.reindex(wanted).fillna(0).astype(np.int64).to_numpy(),
            "best_gap_bps": best.reindex(wanted).to_numpy(dtype=float),
            "wider_uncertainty": ~has_own,
        },
        index=wanted,
    )
    return out


def frequency_for_rows(
    evidence: FrequencyEvidence, isins: pd.Series, trade_dates: pd.Series
) -> pd.DataFrame:
    """As-of frequency for each (ISIN, valuation date) pair, one inference per distinct date.

    Args:
        evidence: Output of :func:`build_evidence`.
        isins: ISIN of each row.
        trade_dates: Valuation date of each row (aligned with ``isins``).

    Returns:
        A frame with the index of ``isins`` and the columns of :func:`infer_frequency_asof`,
        one row per input row.
    """
    pieces = []
    dates = pd.to_datetime(trade_dates)
    for day in sorted(dates.unique()):
        mask = (dates == day).to_numpy()
        inferred = infer_frequency_asof(evidence, pd.Timestamp(day), isins[mask])
        piece = inferred.loc[isins[mask].to_numpy()]
        piece.index = isins.index[mask]
        pieces.append(piece)
    if not pieces:
        return pd.DataFrame(
            columns=[
                "frequency",
                "source",
                "reason",
                "n_history_rows",
                "best_gap_bps",
                "wider_uncertainty",
            ]
        )
    return pd.concat(pieces).sort_index()
