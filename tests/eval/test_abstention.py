"""The abstention share is computed from raw counts and reported as a headline number."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.app.demo import _summary_lines
from yubi_valuation.data.loader import LoadResult
from yubi_valuation.eval.abstention import UNKNOWN_REASON, abstention_summary


def random_world(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_bonds = 60
    reasons = ["amortising", "perpetual;market_linked", "zero_coupon_ambiguous"]
    master = pd.DataFrame(
        {
            "isin": [f"INE{i:04d}A07001" for i in range(n_bonds)],
            "is_supported": rng.random(n_bonds) > 0.3,
        }
    )
    master["unsupported_reason"] = [
        "" if ok else reasons[int(rng.integers(0, 3))] for ok in master["is_supported"]
    ]
    rows = []
    for _ in range(400):
        i = int(rng.integers(0, n_bonds + 5))  # the last five bonds are not in the master
        rows.append(
            {
                "isin": f"INE{i:04d}A07001",
                "segment": "otc" if rng.random() < 0.6 else "capital_market",
                "num_trades": float(rng.integers(1, 9)),
            }
        )
    return pd.DataFrame(rows), master


def brute_force(trades: pd.DataFrame, master: pd.DataFrame) -> dict[str, float]:
    """Independent loop implementation of the shares."""
    supported = dict(zip(master["isin"], master["is_supported"], strict=True))
    total = abst = 0.0
    rows_abst = 0
    bonds: dict[str, bool] = {}
    for isin, num in zip(trades["isin"], trades["num_trades"], strict=True):
        flag = not supported.get(isin, False)
        bonds[isin] = flag
        total += num
        if flag:
            abst += num
            rows_abst += 1
    return {
        "bonds": len(bonds),
        "bonds_abst": sum(bonds.values()),
        "trades": total,
        "trades_abst": abst,
        "rows_abst": rows_abst,
    }


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shares_match_a_brute_force_count(seed: int) -> None:
    trades, master = random_world(seed)
    expected = brute_force(trades, master)
    summary = abstention_summary(trades, master)
    assert summary.bonds_total == expected["bonds"]
    assert summary.bonds_abstained == expected["bonds_abst"]
    assert summary.trades_total == pytest.approx(expected["trades"])
    assert summary.trades_abstained == pytest.approx(expected["trades_abst"])
    assert summary.rows_total == len(trades)
    assert summary.rows_abstained == expected["rows_abst"]
    assert summary.bond_share == pytest.approx(expected["bonds_abst"] / expected["bonds"])
    assert summary.trade_share == pytest.approx(expected["trades_abst"] / expected["trades"])


def test_breakdowns_add_up_to_the_totals() -> None:
    trades, master = random_world(4)
    summary = abstention_summary(trades, master)
    assert summary.by_reason["rows"].sum() == summary.rows_abstained
    assert summary.by_reason["trades"].sum() == pytest.approx(summary.trades_abstained)
    assert summary.by_segment["rows"].sum() == summary.rows_total
    assert summary.by_segment["trades_abstained"].sum() == pytest.approx(summary.trades_abstained)
    # Only the first listed reason of a multi-reason string is used.
    assert "perpetual" in set(summary.by_reason["reason"])
    assert not any(";" in r for r in summary.by_reason["reason"])


def test_bond_missing_from_the_master_abstains_with_an_explicit_reason() -> None:
    trades = pd.DataFrame(
        {
            "isin": ["INE0000A07001", "INE9999A07001"],
            "segment": ["otc"] * 2,
            "num_trades": [3.0, 1.0],
        }
    )
    master = pd.DataFrame(
        {"isin": ["INE0000A07001"], "is_supported": [True], "unsupported_reason": [""]}
    )
    summary = abstention_summary(trades, master)
    assert summary.bonds_abstained == 1 and summary.trade_share == pytest.approx(0.25)
    assert list(summary.by_reason["reason"]) == [UNKNOWN_REASON]


def test_headline_states_both_shares_and_the_counts() -> None:
    trades, master = random_world(5)
    summary = abstention_summary(trades, master)
    text = summary.headline()
    assert f"{summary.bond_share:.1%} of traded bonds" in text
    assert f"{summary.trade_share:.1%} of trades" in text
    assert f"{summary.bonds_abstained:,} of {summary.bonds_total:,}" in text
    assert text.startswith("ABSTAINS")


def test_sample_summary_agrees_with_the_master_and_the_cli_prints_it(
    sample_result: LoadResult,
) -> None:
    trades, master = sample_result.trades, sample_result.bond_master
    summary = abstention_summary(trades, master)
    traded = master[master["isin"].isin(set(trades["isin"]))]
    assert summary.bonds_total == len(traded)
    assert summary.bonds_abstained == int((~traded["is_supported"]).sum())
    assert 0.0 < summary.bond_share < 1.0
    assert set(summary.by_segment["segment"]) == set(trades["segment"])
    lines = _summary_lines(sample_result)
    assert any(line.startswith("ABSTENTION") and summary.headline() in line for line in lines)
