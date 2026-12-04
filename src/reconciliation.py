"""
Reconciliation engine — matches internal fills vs venue reports and flags breaks.

Detection logic
---------------
1. Full outer join on trade_id.
2. Matched rows → check qty tolerance and price tolerance.
3. Internal-only rows → MISSING_FILL_VENUE (venue never reported)
4. Venue-only rows   → MISSING_FILL_INTERNAL (internal book missing)
"""
from __future__ import annotations

import pandas as pd

from config import PRICE_TOL, QTY_TOL


def reconcile(
    internal: pd.DataFrame,
    venue: pd.DataFrame,
    price_tol: float = PRICE_TOL,
    qty_tol: int = QTY_TOL,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    internal   Internal book fills (trade_id, venue, symbol, side, qty, fill_price, …)
    venue      Venue-reported fills (same schema)
    price_tol  Absolute price tolerance (default 0.5 cents)
    qty_tol    Absolute quantity tolerance (default 0 → exact match)

    Returns
    -------
    recon_df   One row per trade_id, with detected break type(s) or 'CLEAN'
    """
    int_ = internal.copy().rename(
        columns={
            "qty": "int_qty",
            "fill_price": "int_price",
            "timestamp": "int_ts",
            "side": "int_side",
            "symbol": "int_symbol",
            "venue": "int_venue",
        }
    )
    ven_ = venue.copy().rename(
        columns={
            "qty": "ven_qty",
            "fill_price": "ven_price",
            "timestamp": "ven_ts",
            "side": "ven_side",
            "symbol": "ven_symbol",
            "venue": "ven_venue",
        }
    )

    merged = pd.merge(int_, ven_, on="trade_id", how="outer", indicator=True)

    rows = []
    for _, row in merged.iterrows():
        tid = row["trade_id"]
        m = row["_merge"]

        if m == "left_only":
            # Internal has fill; venue did not report → MISSING_FILL_VENUE
            rows.append(
                dict(
                    trade_id=tid,
                    detected_break="MISSING_FILL_VENUE",
                    int_qty=row.get("int_qty"),
                    ven_qty=None,
                    int_price=row.get("int_price"),
                    ven_price=None,
                    venue=row.get("int_venue"),
                    symbol=row.get("int_symbol"),
                )
            )

        elif m == "right_only":
            # Venue has fill; internal book missing → MISSING_FILL_INTERNAL
            rows.append(
                dict(
                    trade_id=tid,
                    detected_break="MISSING_FILL_INTERNAL",
                    int_qty=None,
                    ven_qty=row.get("ven_qty"),
                    int_price=None,
                    ven_price=row.get("ven_price"),
                    venue=row.get("ven_venue"),
                    symbol=row.get("ven_symbol"),
                )
            )

        else:
            # Both sides present — check qty and price
            int_qty = row["int_qty"]
            ven_qty = row["ven_qty"]
            int_price = row["int_price"]
            ven_price = row["ven_price"]

            qty_diff = abs(int(int_qty) - int(ven_qty)) if (
                pd.notna(int_qty) and pd.notna(ven_qty)
            ) else None
            price_diff = abs(float(int_price) - float(ven_price)) if (
                pd.notna(int_price) and pd.notna(ven_price)
            ) else None

            breaks = []
            if qty_diff is not None and qty_diff > qty_tol:
                breaks.append("QTY_MISMATCH")
            if price_diff is not None and price_diff > price_tol:
                breaks.append("PRICE_MISMATCH")

            detected = "|".join(breaks) if breaks else "CLEAN"
            rows.append(
                dict(
                    trade_id=tid,
                    detected_break=detected,
                    int_qty=int_qty,
                    ven_qty=ven_qty,
                    int_price=int_price,
                    ven_price=ven_price,
                    qty_diff=qty_diff,
                    price_diff=price_diff,
                    venue=row.get("int_venue") or row.get("ven_venue"),
                    symbol=row.get("int_symbol") or row.get("ven_symbol"),
                )
            )

    recon_df = pd.DataFrame(rows)
    recon_df["is_break"] = recon_df["detected_break"] != "CLEAN"
    return recon_df


def compute_detection_metrics(
    recon_df: pd.DataFrame,
    break_manifest: pd.DataFrame,
) -> dict:
    """
    Compute precision, recall, F1 on injected break detection.

    A detected row is a True Positive if its trade_id is in the break_manifest.
    """
    detected_breaks = set(recon_df.loc[recon_df["is_break"], "trade_id"].unique())
    actual_breaks = set(break_manifest["trade_id"].unique())

    tp = len(detected_breaks & actual_breaks)
    fp = len(detected_breaks - actual_breaks)
    fn = len(actual_breaks - detected_breaks)
    tn_proxy = len(recon_df) - len(detected_breaks) - fn  # approx

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn_proxy": tn_proxy,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n_actual_breaks": len(actual_breaks),
        "n_detected_breaks": len(detected_breaks),
        "total_trades_reconciled": len(recon_df),
    }
