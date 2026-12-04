"""
run_mvp.py — Desk Risk & Reconciliation Toolkit
================================================
Runs the full pipeline end-to-end and prints a summary report.

Usage (from projects/ root):
    python quantitative-analyst/05_qa_desk_risk_recon/scripts/run_mvp.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# shared utilities
SHARED = ROOT.parent.parent / "shared"
sys.path.insert(0, str(SHARED))

import pandas as pd

from config import OUTPUTS, SEED
from markouts import compute_markouts, venue_markout_summary
from position_tracker import compute_positions
from reconciliation import compute_detection_metrics, reconcile
from trade_simulator import simulate_trades
from venue_scorecard import build_scorecard


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    # ── 1. Simulate trades ─────────────────────────────────────────────────────
    print("=" * 65)
    print("DESK RISK & RECONCILIATION TOOLKIT — MVP")
    print("=" * 65)
    print("\n[1] Simulating trades across NASDAQ / NYSE with injected breaks...")
    internal, venue_rpt, break_manifest = simulate_trades(seed=SEED)

    print(f"    Internal book:   {len(internal):,} fills")
    print(f"    Venue report:    {len(venue_rpt):,} fills")
    print(f"    Injected breaks: {len(break_manifest):,}")
    print(f"    Break types:\n{break_manifest['break_type'].value_counts().to_string()}")

    internal.to_csv(OUTPUTS / "internal_book.csv", index=False)
    venue_rpt.to_csv(OUTPUTS / "venue_report.csv", index=False)
    break_manifest.to_csv(OUTPUTS / "break_manifest.csv", index=False)

    # ── 2. Reconciliation ──────────────────────────────────────────────────────
    print("\n[2] Running reconciliation engine...")
    recon_df = reconcile(internal, venue_rpt)
    recon_df.to_csv(OUTPUTS / "reconciliation_report.csv", index=False)

    n_detected = recon_df["is_break"].sum()
    print(f"    Rows reconciled: {len(recon_df):,}")
    print(f"    Detected breaks: {n_detected:,}")
    print(
        recon_df[recon_df["is_break"]]["detected_break"]
        .value_counts()
        .rename_axis("detected_type")
        .reset_index(name="count")
        .to_string(index=False)
    )

    # ── 3. Detection metrics ───────────────────────────────────────────────────
    print("\n[3] Computing detection precision / recall / F1...")
    metrics = compute_detection_metrics(recon_df, break_manifest)
    print(f"    TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
    print(f"    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1        : {metrics['f1']:.4f}")

    # ── 4. Position / PnL ──────────────────────────────────────────────────────
    print("\n[4] Computing positions and PnL...")
    pos_df, pnl_df, limit_df = compute_positions(internal)
    pos_df.to_csv(OUTPUTS / "positions.csv", index=False)
    pnl_df.to_csv(OUTPUTS / "pnl_per_trade.csv", index=False)
    limit_df.to_csv(OUTPUTS / "inventory_limit_breaches.csv", index=False)

    total_realised = pos_df["realised_pnl"].sum()
    total_unrealised = pos_df["unrealised_pnl"].sum()
    n_breaches = len(limit_df)
    print(f"    Total realised PnL   : ${total_realised:,.2f}")
    print(f"    Total unrealised PnL : ${total_unrealised:,.2f}")
    print(f"    Inventory limit breaches: {n_breaches}")

    top_pos = pos_df.nlargest(5, "total_pnl")[["symbol", "venue", "net_position", "total_pnl"]]
    print("\n    Top 5 P&L positions:")
    print(top_pos.to_string(index=False))

    # ── 5. Markouts ───────────────────────────────────────────────────────────
    print("\n[5] Computing fill-vs-mid markouts (1/5/15/30 min)...")
    markout_df = compute_markouts(internal, seed=SEED)
    markout_df.to_csv(OUTPUTS / "markouts.csv", index=False)

    mko_summary = venue_markout_summary(markout_df)
    mko_summary.to_csv(OUTPUTS / "markout_summary.csv", index=False)
    print(mko_summary.to_string(index=False))

    # ── 6. Venue scorecard ────────────────────────────────────────────────────
    print("\n[6] Building venue scorecard...")
    scorecard = build_scorecard(internal, recon_df, markout_df)
    scorecard.to_csv(OUTPUTS / "venue_scorecard.csv", index=False)
    print(scorecard.to_string(index=False))

    # ── 7. Research memo ──────────────────────────────────────────────────────
    meta = {
        "n_internal_fills": len(internal),
        "n_venue_fills": len(venue_rpt),
        "n_injected_breaks": int(len(break_manifest)),
        "n_detected_breaks": int(n_detected),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "total_realised_pnl": round(total_realised, 2),
        "total_unrealised_pnl": round(total_unrealised, 2),
        "n_inventory_breaches": n_breaches,
    }
    (OUTPUTS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    memo = f"""# Research Memo — Desk Risk & Reconciliation Toolkit

## Hypothesis / job
A trading-desk reconciliation engine should achieve near-perfect recall on injected
breaks (qty mismatches, price mismatches, missing fills) while keeping false-positive
noise low, so ops teams can triage only real exceptions.

## Design
- **Venues simulated**: NASDAQ, NYSE (equities SPY/AAPL/MSFT/NVDA/AMZN) + BTC-USD / ETH-USD labels
- **Break injection rate**: {100 * metrics['n_actual_breaks'] / meta['n_internal_fills']:.1f}% of trades
- **Break types**: QTY_MISMATCH, PRICE_MISMATCH, MISSING_FILL_INTERNAL, MISSING_FILL_VENUE
- **Detection**: outer-join on trade_id → tolerance check (price ±${0.005:.3f}, qty exact)
- **Position engine**: FIFO realised PnL, inventory limit monitoring, unrealised mark-to-last-fill
- **Markouts**: fill vs simulated mid at 1 / 5 / 15 / 30-minute horizons

## Results

| Metric | Value |
|---|---|
| Injected breaks | {metrics['n_actual_breaks']} |
| Detected breaks | {metrics['n_detected_breaks']} |
| TP | {metrics['tp']} |
| FP | {metrics['fp']} |
| FN | {metrics['fn']} |
| **Precision** | **{metrics['precision']:.4f}** |
| **Recall** | **{metrics['recall']:.4f}** |
| **F1** | **{metrics['f1']:.4f}** |
| Total realised PnL | ${meta['total_realised_pnl']:,.2f} |
| Inventory limit breaches | {n_breaches} |

## Limitations
- Simulated prices: GBM noise — real microstructure (spread, queue) not modelled
- FIFO PnL ignores transaction costs / commissions
- Mid-price series is synthetic; real markouts require NBBO feed
- Venue scoring uses simulated markouts; real routing decisions use live latency + fill quality

## Sources
- Trade reconciliation: standard ops/prime-brokerage break taxonomy
- Markout methodology: Almgren & Chriss (2001), market microstructure literature
- Venue scorecard: TCA best-execution framework (MiFID II / RegNMS principles)
"""
    (OUTPUTS / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")

    print("\n" + "=" * 65)
    print("QA5 Desk Risk & Recon complete →", OUTPUTS)
    print("=" * 65)


if __name__ == "__main__":
    main()
