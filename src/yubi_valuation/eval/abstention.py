r"""How much of the market the engine refuses to price: a headline number, never a footnote.

A bond abstains when ``bond_master.is_supported`` is false (amortising, perpetual,
market-linked, unknown face value, ambiguous zero coupon, ...): the pricing maths in
:mod:`yubi_valuation.pricing` does not describe its cash flows, so any value would be a guess.
A traded bond missing from the master is treated as abstained (unknown instrument).

Shares reported, each over everything that traded in the loaded window:

.. math:: s_\text{bonds} = \frac{\#\{\text{abstained bonds}\}}{\#\{\text{traded bonds}\}},
          \qquad
          s_\text{trades} = \frac{\sum_{\text{abstained rows}} n_\text{trades}}
                                 {\sum_{\text{all rows}} n_\text{trades}}

where :math:`n_\text{trades}` is the "No. of Trades" count of a (bond, day, venue) row. Rows
are also reported, per segment and per reason. Any evaluation that excludes abstained
instruments must quote these numbers next to its metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

UNKNOWN_REASON = "not_in_bond_master"


@dataclass(frozen=True)
class AbstentionSummary:
    """Abstention counts over everything that traded.

    Attributes:
        bonds_total: Distinct traded bonds.
        bonds_abstained: Traded bonds that are unsupported (or missing from the master).
        trades_total: Sum of ``num_trades`` over all rows.
        trades_abstained: Sum of ``num_trades`` over rows of abstained bonds.
        rows_total: Number of trade rows.
        rows_abstained: Number of rows of abstained bonds.
        by_segment: One row per segment with the same counts and shares.
        by_reason: One row per first-listed reason with bonds and trades abstained.
    """

    bonds_total: int
    bonds_abstained: int
    trades_total: float
    trades_abstained: float
    rows_total: int
    rows_abstained: int
    by_segment: pd.DataFrame
    by_reason: pd.DataFrame

    @property
    def bond_share(self) -> float:
        """Share of traded bonds the engine abstains on."""
        return self.bonds_abstained / self.bonds_total if self.bonds_total else 0.0

    @property
    def trade_share(self) -> float:
        """Share of trades (weighted by ``num_trades``) the engine abstains on."""
        return self.trades_abstained / self.trades_total if self.trades_total else 0.0

    def headline(self) -> str:
        """One sentence to print above any evaluation table."""
        return (
            f"ABSTAINS on {self.bond_share:.1%} of traded bonds "
            f"({self.bonds_abstained:,} of {self.bonds_total:,}) and {self.trade_share:.1%} "
            f"of trades ({self.trades_abstained:,.0f} of {self.trades_total:,.0f}); "
            f"{self.rows_abstained:,} of {self.rows_total:,} trade rows. "
            "Unsupported instruments are not valued and are not in any error metric."
        )


def abstention_summary(trades: pd.DataFrame, master: pd.DataFrame) -> AbstentionSummary:
    """Compute abstention shares from the loader's ``trades`` and ``bond_master`` tables."""
    flags = master.set_index("isin")["is_supported"].astype(bool)
    reasons = master.set_index("isin")["unsupported_reason"].fillna("").astype(str)
    frame = pd.DataFrame(
        {
            "isin": trades["isin"].astype(str).to_numpy(),
            "segment": trades["segment"].astype(str).to_numpy(),
            "num_trades": trades["num_trades"].astype(float).to_numpy(),
        }
    )
    supported = frame["isin"].map(flags)
    frame["abstained"] = ~supported.fillna(False).astype(bool)
    first = frame["isin"].map(reasons).fillna("").str.split(";").str[0]
    frame["reason"] = first.where(first != "", UNKNOWN_REASON).where(frame["abstained"], "")

    per_bond = frame.groupby("isin")["abstained"].first()
    seg_rows = []
    for segment, part in frame.groupby("segment"):
        bonds = part.groupby("isin")["abstained"].first()
        seg_rows.append(
            {
                "segment": segment,
                "bonds": len(bonds),
                "bonds_abstained": int(bonds.sum()),
                "bond_share": float(bonds.mean()),
                "trades": float(part["num_trades"].sum()),
                "trades_abstained": float(part.loc[part["abstained"], "num_trades"].sum()),
                "trade_share": float(
                    part.loc[part["abstained"], "num_trades"].sum()
                    / max(part["num_trades"].sum(), 1.0)
                ),
                "rows": len(part),
                "rows_abstained": int(part["abstained"].sum()),
            }
        )
    abst = frame[frame["abstained"]]
    by_reason = (
        abst.groupby("reason")
        .agg(
            bonds=("isin", "nunique"),
            trades=("num_trades", "sum"),
            rows=("isin", "size"),
        )
        .sort_values(["bonds", "trades"], ascending=False, kind="stable")
        .reset_index()
    )
    return AbstentionSummary(
        bonds_total=len(per_bond),
        bonds_abstained=int(per_bond.sum()),
        trades_total=float(frame["num_trades"].sum()),
        trades_abstained=float(frame.loc[frame["abstained"], "num_trades"].sum()),
        rows_total=len(frame),
        rows_abstained=int(frame["abstained"].sum()),
        by_segment=pd.DataFrame(seg_rows),
        by_reason=by_reason,
    )
