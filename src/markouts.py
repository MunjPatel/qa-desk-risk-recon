"""
Fill-vs-mid markout analysis.

Markout(h) = (fill_price - mid_at_fill_plus_h) * direction
           where direction = +1 for BUY, -1 for SELL

A positive markout means the fill got a better price than the market moved to → good execution.
A negative markout means adverse selection / poor fill quality.

Since we don't have a live order book, we simulate a mid-price series per symbol
using the fill timestamps + GBM noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import MARKOUT_HORIZONS, SEED


def _build_mid_series(
    df: pd.DataFrame,
    symbol: str,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Build a minute-resolution mid-price series for a symbol from its fill prices.
    Returns a Series indexed by minute offset from session open.
    """
    sub = df[df["symbol"] == symbol].sort_values("timestamp")
    if sub.empty:
        return pd.Series(dtype=float)

    session_open = sub["timestamp"].min().floor("min")
    prices = sub["fill_price"].values
    sigma = np.std(np.diff(prices)) / np.mean(prices) if len(prices) > 1 else 0.001

    # Build a 390-bar (1 trading day) minute path
    n_bars = 390
    logrets = rng.normal(0.0, max(sigma, 1e-5), n_bars)
    path = prices[0] * np.exp(np.cumsum(logrets))
    minutes = pd.date_range(session_open, periods=n_bars, freq="min")
    return pd.Series(path, index=minutes)


def compute_markouts(
    internal_book: pd.DataFrame,
    seed: int = SEED,
    horizons: list[int] = MARKOUT_HORIZONS,
) -> pd.DataFrame:
    """
    Compute fill-vs-mid markouts at multiple horizons.

    Returns a DataFrame with columns:
        trade_id, symbol, venue, side, qty, fill_price, mid_price,
        markout_1, markout_5, markout_15, markout_30  (in bps)
    """
    rng = np.random.default_rng(seed + 7)
    df = internal_book.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Build mid series per symbol
    mid_series: dict[str, pd.Series] = {}
    for sym in df["symbol"].unique():
        mid_series[sym] = _build_mid_series(df, sym, rng)

    rows = []
    for _, row in df.iterrows():
        sym = row["symbol"]
        ts = row["timestamp"].floor("min")
        fill_price = float(row["fill_price"])
        direction = 1 if row["side"] == "BUY" else -1
        mids = mid_series.get(sym, pd.Series(dtype=float))

        # Mid at fill time
        mid_at_fill = mids.asof(ts) if not mids.empty else fill_price

        markouts = {}
        for h in horizons:
            future_ts = ts + pd.Timedelta(minutes=h)
            mid_future = mids.asof(future_ts) if not mids.empty else fill_price
            if pd.isna(mid_future):
                mid_future = fill_price
            # Markout in bps: positive = we did better than mid moved
            # BUY markout: mid went up → we got it cheaper → positive
            # SELL markout: mid went down → we sold higher → positive
            if fill_price > 0:
                mkout_bps = direction * (mid_future - fill_price) / fill_price * 10_000
            else:
                mkout_bps = 0.0
            markouts[f"markout_{h}m_bps"] = round(mkout_bps, 4)

        rows.append(
            dict(
                trade_id=row["trade_id"],
                symbol=sym,
                venue=row["venue"],
                side=row["side"],
                qty=row["qty"],
                fill_price=fill_price,
                mid_at_fill=round(mid_at_fill, 4) if not pd.isna(mid_at_fill) else fill_price,
                **markouts,
            )
        )

    return pd.DataFrame(rows)


def venue_markout_summary(markout_df: pd.DataFrame) -> pd.DataFrame:
    """Average markouts per venue and direction."""
    mkout_cols = [c for c in markout_df.columns if c.startswith("markout_")]
    return (
        markout_df.groupby(["venue", "side"])[mkout_cols]
        .mean()
        .round(4)
        .reset_index()
    )
