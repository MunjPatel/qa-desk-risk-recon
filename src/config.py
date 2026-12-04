"""Configuration for Desk Risk & Reconciliation toolkit."""
from __future__ import annotations

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_DIR = ROOT / "data" / "cache"

# ── Simulation ─────────────────────────────────────────────────────────────────
SEED = 42
N_TRADES = 300          # total trades to simulate (per venue)
BREAK_RATE = 0.08       # fraction of trades that get a fault injected

# Venues: equities + optional crypto-label venues
VENUES = ["NASDAQ", "NYSE"]
VENUE_LABELS_CRYPTO = ["BTC-USD-DESK", "ETH-USD-DESK"]   # treated as equities internally, labelled crypto-like

SYMBOLS = ["SPY", "AAPL", "MSFT", "NVDA", "AMZN"]
SYMBOLS_CRYPTO = ["BTC-USD", "ETH-USD"]

# ── Risk limits ────────────────────────────────────────────────────────────────
INVENTORY_LIMIT = {s: 5_000 for s in SYMBOLS}  # max net shares per symbol
INVENTORY_LIMIT.update({s: 10 for s in SYMBOLS_CRYPTO})

# ── Recon tolerances ──────────────────────────────────────────────────────────
PRICE_TOL = 0.005       # 0.5 cents absolute tolerance for price match
QTY_TOL = 0             # exact quantity match (integer shares)

# ── Markout horizons (in trade-time index units, 1 unit ≈ 1 min) ──────────────
MARKOUT_HORIZONS = [1, 5, 15, 30]  # minutes

# ── Break types ───────────────────────────────────────────────────────────────
BREAK_TYPES = ["QTY_MISMATCH", "PRICE_MISMATCH", "MISSING_FILL_INTERNAL", "MISSING_FILL_VENUE"]
