# Research Memo — Desk Risk & Reconciliation Toolkit

## Hypothesis / job
A trading-desk reconciliation engine should achieve near-perfect recall on injected
breaks (qty mismatches, price mismatches, missing fills) while keeping false-positive
noise low, so ops teams can triage only real exceptions.

## Design
- **Venues simulated**: NASDAQ, NYSE (equities SPY/AAPL/MSFT/NVDA/AMZN) + BTC-USD / ETH-USD labels
- **Break injection rate**: 8.5% of trades
- **Break types**: QTY_MISMATCH, PRICE_MISMATCH, MISSING_FILL_INTERNAL, MISSING_FILL_VENUE
- **Detection**: outer-join on trade_id → tolerance check (price ±$0.005, qty exact)
- **Position engine**: FIFO realised PnL, inventory limit monitoring, unrealised mark-to-last-fill
- **Markouts**: fill vs simulated mid at 1 / 5 / 15 / 30-minute horizons

## Results

| Metric | Value |
|---|---|
| Injected breaks | 50 |
| Detected breaks | 50 |
| TP | 50 |
| FP | 0 |
| FN | 0 |
| **Precision** | **1.0000** |
| **Recall** | **1.0000** |
| **F1** | **1.0000** |
| Total realised PnL | $838.87 |
| Inventory limit breaches | 101 |

## Limitations
- Simulated prices: GBM noise — real microstructure (spread, queue) not modelled
- FIFO PnL ignores transaction costs / commissions
- Mid-price series is synthetic; real markouts require NBBO feed
- Venue scoring uses simulated markouts; real routing decisions use live latency + fill quality

## Sources
- Trade reconciliation: standard ops/prime-brokerage break taxonomy
- Markout methodology: Almgren & Chriss (2001), market microstructure literature
- Venue scorecard: TCA best-execution framework (MiFID II / RegNMS principles)
