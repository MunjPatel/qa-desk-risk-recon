"""
Venue scorecard — ranks venues on fill quality and recon health.

Metrics per venue
-----------------
fill_count          total fills
break_count         number of reconciliation breaks
break_rate          breaks / fills
avg_markout_1m_bps  average 1-minute markout (bps)
avg_markout_5m_bps
avg_markout_15m_bps
avg_markout_30m_bps
avg_spread_bps      fill price deviation from mid at fill (bps)
score               composite rank (lower is better)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_scorecard(
    internal_book: pd.DataFrame,
    recon_df: pd.DataFrame,
    markout_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a composite venue scorecard.

    Returns one row per venue with metrics and a composite 'score' column.
    Score = 0.4 * break_rate_rank + 0.6 * adverse_markout_rank (1 = best).
    """
    venues = internal_book["venue"].unique()

    rows = []
    for venue in venues:
        fills = internal_book[internal_book["venue"] == venue]
        breaks = recon_df[(recon_df["venue"] == venue) & (recon_df["is_break"])]
        mko = markout_df[markout_df["venue"] == venue]

        fill_count = len(fills)
        break_count = len(breaks)
        break_rate = break_count / fill_count if fill_count > 0 else 0.0

        # Spread: abs(fill_price - mid_at_fill) / mid_at_fill * 10_000
        if not mko.empty and "mid_at_fill" in mko.columns:
            spread_bps = (
                (mko["fill_price"] - mko["mid_at_fill"]).abs()
                / mko["mid_at_fill"].replace(0, np.nan)
                * 10_000
            ).mean()
        else:
            spread_bps = np.nan

        mkout_cols = {
            c: mko[c].mean() if not mko.empty and c in mko.columns else np.nan
            for c in [
                "markout_1m_bps",
                "markout_5m_bps",
                "markout_15m_bps",
                "markout_30m_bps",
            ]
        }

        rows.append(
            dict(
                venue=venue,
                fill_count=fill_count,
                break_count=break_count,
                break_rate=round(break_rate, 4),
                avg_spread_bps=round(spread_bps, 4) if not np.isnan(spread_bps) else np.nan,
                **{k: round(v, 4) if not np.isnan(v) else np.nan for k, v in mkout_cols.items()},
            )
        )

    sc = pd.DataFrame(rows)

    # Composite score: lower break_rate + better (more positive) avg 5m markout
    # Rank: 1 = best
    sc["break_rate_rank"] = sc["break_rate"].rank(method="min")
    # For markout: higher is better → negative rank direction
    sc["markout_rank"] = sc["markout_5m_bps"].rank(method="min", ascending=False)
    sc["score"] = (0.4 * sc["break_rate_rank"] + 0.6 * sc["markout_rank"]).round(3)
    sc["overall_rank"] = sc["score"].rank(method="min").astype(int)
    sc = sc.sort_values("score").drop(columns=["break_rate_rank", "markout_rank"])

    return sc
