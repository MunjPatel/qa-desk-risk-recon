"""
Position & PnL tracker.

Processes an internal fill book chronologically:
  - Net position per (symbol, venue)
  - Realised PnL via FIFO queue
  - Unrealised PnL against last fill price as proxy for mark
  - Inventory limit monitoring (flags breaches)
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from config import INVENTORY_LIMIT


def _fifo_realised_pnl(queue: deque, qty_sell: int, sell_price: float) -> float:
    """Pop lots FIFO and compute realised PnL for a sell of qty_sell shares."""
    pnl = 0.0
    remaining = qty_sell
    while remaining > 0 and queue:
        lot_qty, lot_price = queue[0]
        fill = min(lot_qty, remaining)
        pnl += fill * (sell_price - lot_price)
        remaining -= fill
        if fill == lot_qty:
            queue.popleft()
        else:
            queue[0] = (lot_qty - fill, lot_price)
    return pnl


def compute_positions(internal_book: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Parameters
    ----------
    internal_book   DataFrame from trade_simulator (must have: trade_id, venue,
                    symbol, side, qty, fill_price, timestamp)

    Returns
    -------
    pos_df          Net position per (symbol, venue) at end of session
    pnl_df          Per-trade realised PnL
    limit_df        Inventory limit breach events
    """
    df = internal_book.sort_values("timestamp").copy()

    # State per (symbol, venue)
    nets: dict[tuple, int] = {}
    buy_queues: dict[tuple, deque] = {}  # FIFO lots for realised PnL

    pnl_rows = []
    limit_rows = []

    for _, row in df.iterrows():
        key = (row["symbol"], row["venue"])
        nets.setdefault(key, 0)
        buy_queues.setdefault(key, deque())

        qty = int(row["qty"])
        price = float(row["fill_price"])
        side = row["side"]

        realised = 0.0
        if side == "BUY":
            nets[key] += qty
            buy_queues[key].append((qty, price))
        else:
            nets[key] -= qty
            realised = _fifo_realised_pnl(buy_queues[key], qty, price)

        pnl_rows.append(
            dict(
                trade_id=row["trade_id"],
                symbol=row["symbol"],
                venue=row["venue"],
                side=side,
                qty=qty,
                fill_price=price,
                realised_pnl=round(realised, 4),
                timestamp=row["timestamp"],
            )
        )

        # Inventory check
        sym_limit = INVENTORY_LIMIT.get(row["symbol"], np.inf)
        if abs(nets[key]) > sym_limit:
            limit_rows.append(
                dict(
                    trade_id=row["trade_id"],
                    symbol=row["symbol"],
                    venue=row["venue"],
                    net_position=nets[key],
                    limit=sym_limit,
                    timestamp=row["timestamp"],
                )
            )

    # Build position summary
    pos_rows = []
    for (sym, venue), net in nets.items():
        # Last fill price as mark proxy
        last_price = (
            df[(df["symbol"] == sym) & (df["venue"] == venue)]["fill_price"].iloc[-1]
            if len(df[(df["symbol"] == sym) & (df["venue"] == venue)]) > 0
            else 0.0
        )
        queue = buy_queues[(sym, venue)]
        avg_cost = (
            np.average([p for _, p in queue], weights=[q for q, _ in queue])
            if queue
            else 0.0
        )
        unrealised = net * (last_price - avg_cost) if net > 0 else 0.0
        realised_total = sum(
            r["realised_pnl"]
            for r in pnl_rows
            if r["symbol"] == sym and r["venue"] == venue
        )
        pos_rows.append(
            dict(
                symbol=sym,
                venue=venue,
                net_position=net,
                avg_cost=round(avg_cost, 4),
                mark_price=round(last_price, 4),
                unrealised_pnl=round(unrealised, 4),
                realised_pnl=round(realised_total, 4),
                total_pnl=round(unrealised + realised_total, 4),
                limit=INVENTORY_LIMIT.get(sym, np.inf),
                limit_breach=abs(net) > INVENTORY_LIMIT.get(sym, np.inf),
            )
        )

    pos_df = pd.DataFrame(pos_rows)
    pnl_df = pd.DataFrame(pnl_rows)
    limit_df = pd.DataFrame(limit_rows) if limit_rows else pd.DataFrame(
        columns=["trade_id", "symbol", "venue", "net_position", "limit", "timestamp"]
    )

    return pos_df, pnl_df, limit_df
