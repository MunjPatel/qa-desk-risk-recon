# Desk Risk & Reconciliation Toolkit

**Roles:** Quantitative Analyst / Risk & Ops (Citadel Securities / Jane Street / Wormhole desk-risk style)

Simulates a two-venue equities trading desk (NASDAQ + NYSE, with BTC-USD / ETH-USD as optional crypto-label venues),
injects intentional reconciliation breaks, runs a recon engine, and quantifies detection precision/recall.

```bash
# From projects/ root
python quantitative-analyst/05_qa_desk_risk_recon/scripts/run_mvp.py
streamlit run quantitative-analyst/05_qa_desk_risk_recon/app/dashboard.py
pytest quantitative-analyst/05_qa_desk_risk_recon/tests -q
```

## What it does

| Module | Description |
|---|---|
| `trade_simulator.py` | Synthetic fills across NASDAQ/NYSE with 4 injected break types |
| `reconciliation.py` | Outer-join matcher; flags QTY / PRICE / MISSING breaks; computes precision/recall |
| `position_tracker.py` | FIFO realised PnL, unrealised mark-to-last-fill, inventory limit monitoring |
| `markouts.py` | Fill-vs-mid markout at 1/5/15/30 min horizons (bps) |
| `venue_scorecard.py` | Composite venue ranking: break rate + markout quality |

## Break taxonomy

| Break type | Description |
|---|---|
| `QTY_MISMATCH` | Venue reports different quantity than internal book |
| `PRICE_MISMATCH` | Venue reports different fill price (> $0.005 tolerance) |
| `MISSING_FILL_INTERNAL` | Venue has fill record; internal book does not |
| `MISSING_FILL_VENUE` | Internal book has fill record; venue never confirmed |

## Detection metrics (default seed=42, n=300/venue, break_rate=8%)

Precision / Recall / F1 printed by run_mvp.py and shown in the dashboard gauge.

## Outputs

All CSVs + RESEARCH_MEMO.md written to `outputs/`.


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qa-desk-risk-recon`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
