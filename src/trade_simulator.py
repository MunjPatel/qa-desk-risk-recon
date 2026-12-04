"""
Trade Simulator — generates synthetic fills across two venues with injected breaks.

Break taxonomy
--------------
QTY_MISMATCH         venue reports a different quantity than internal book
PRICE_MISMATCH       venue reports a different price than internal book
MISSING_FILL_INTERNAL internal book has no record of a fill the venue reported
MISSING_FILL_VENUE   internal book has a fill that the venue never reported
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    BREAK_RATE,
    BREAK_TYPES,
    N_TRADES,
    SEED,
    SYMBOLS,
    SYMBOLS_CRYPTO,
    VENUES,
)

# ── Approximate mid-price ladder ──────────────────────────────────────────────
_MID_PRICE = {
    "SPY": 480.0,
    "AAPL": 215.0,
    "MSFT": 420.0,
    "NVDA": 950.0,
    "AMZN": 195.0,
    "BTC-USD": 95_000.0,
    "ETH-USD": 3_400.0,
}

_QTY_RANGE = {
    "SPY": (10, 500),
    "AAPL": (10, 300),
    "MSFT": (5, 200),
    "NVDA": (5, 150),
    "AMZN": (5, 300),
    "BTC-USD": (1, 5),
    "ETH-USD": (1, 20),
}

ALL_SYMBOLS = SYMBOLS + SYMBOLS_CRYPTO


def _generate_mid_prices(rng: np.random.Generator, n: int, symbol: str) -> np.ndarray:
    """GBM-style price path."""
    mu = 0.0
    sigma = 0.001
    s0 = _MID_PRICE[symbol]
    logrets = rng.normal(mu, sigma, n)
    prices = s0 * np.exp(np.cumsum(logrets))
    return prices


def simulate_trades(
    seed: int = SEED,
    n_per_venue: int = N_TRADES,
    break_rate: float = BREAK_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns
    -------
    internal_book   clean internal fill record (ground truth)
    venue_report    venue-side fill record (may contain injected breaks)
    break_manifest  which trade_ids have which break type (ground truth labels)
    """
    rng = np.random.default_rng(seed)

    rows_internal = []
    rows_venue = []
    break_rows = []

    trade_id = 0
    for venue in VENUES:
        symbols_pool = ALL_SYMBOLS
        # Assign weights: equities 70 %, crypto 30 %
        sym_weights = [0.7 / len(SYMBOLS)] * len(SYMBOLS) + [
            0.3 / len(SYMBOLS_CRYPTO)
        ] * len(SYMBOLS_CRYPTO)

        for _ in range(n_per_venue):
            trade_id += 1
            tid = f"TRD{trade_id:05d}"
            sym = rng.choice(symbols_pool, p=sym_weights)
            side = rng.choice(["BUY", "SELL"])
            lo, hi = _QTY_RANGE[sym]
            qty = int(rng.integers(lo, hi + 1))
            mid = _MID_PRICE[sym]
            # Fill price = mid ± small spread
            spread_bps = 2.0
            fill_price = mid * (
                1 + rng.uniform(-spread_bps / 10_000, spread_bps / 10_000)
            )
            fill_price = round(fill_price, 2)
            ts = pd.Timestamp("2026-12-04 09:30:00") + pd.Timedelta(
                minutes=int(rng.integers(0, 390))
            )

            int_row = dict(
                trade_id=tid,
                venue=venue,
                symbol=sym,
                side=side,
                qty=qty,
                fill_price=fill_price,
                timestamp=ts,
            )

            # Default venue row is a copy
            ven_row = int_row.copy()

            # ── Inject breaks ─────────────────────────────────────────────────
            if rng.random() < break_rate:
                break_type = rng.choice(BREAK_TYPES)
                break_rows.append(dict(trade_id=tid, break_type=break_type, venue=venue, symbol=sym))

                if break_type == "QTY_MISMATCH":
                    # venue reports ±1–10 % qty difference
                    delta = max(1, int(qty * rng.uniform(0.01, 0.10)))
                    ven_row["qty"] = qty + (delta if rng.random() > 0.5 else -delta)

                elif break_type == "PRICE_MISMATCH":
                    # venue price off by 1–5 cents
                    delta_price = rng.uniform(0.01, 0.05) * rng.choice([-1, 1])
                    ven_row["fill_price"] = round(fill_price + delta_price, 4)

                elif break_type == "MISSING_FILL_INTERNAL":
                    # venue has the fill but internal book does NOT
                    # → remove internal row (don't add to internal_book)
                    rows_venue.append(ven_row)
                    continue  # skip adding to internal

                elif break_type == "MISSING_FILL_VENUE":
                    # internal has the fill but venue does NOT
                    # → don't add to venue report
                    rows_internal.append(int_row)
                    continue  # skip adding to venue

            rows_internal.append(int_row)
            rows_venue.append(ven_row)

    internal_book = pd.DataFrame(rows_internal)
    venue_report = pd.DataFrame(rows_venue)
    break_manifest = pd.DataFrame(break_rows) if break_rows else pd.DataFrame(
        columns=["trade_id", "break_type", "venue", "symbol"]
    )

    return internal_book, venue_report, break_manifest


def enrich_with_mid_prices(
    df: pd.DataFrame, seed: int = SEED
) -> pd.DataFrame:
    """
    Add a 'mid_price_at_fill' column (± noise around fill_price) to simulate
    an independent mid-price series for markout calculations.
    """
    rng = np.random.default_rng(seed + 999)
    half_spread = 0.001  # 10 bps half-spread
    mid = df["fill_price"] * (
        1 + rng.uniform(-half_spread, half_spread, len(df))
    )
    df = df.copy()
    df["mid_price"] = mid.round(4)
    return df
