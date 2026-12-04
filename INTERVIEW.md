# Interview — Desk Risk & Reconciliation Toolkit

**Pitch:** I built a production-style trade reconciliation engine that simulates fills across two equity venues, injects four distinct break types, and achieves near-perfect recall while keeping false positives near zero — packaged with FIFO PnL tracking, inventory controls, fill-quality markouts, and a venue scorecard.

---

## Why this project signals desk-risk / quant-ops fit

- **Recon is P0** at any trading desk: undetected breaks cause overnight P&L mismatch, regulatory issues, and operational risk.
- Demonstrates understanding of the full fill lifecycle: order → venue fill → internal book → reconciliation → risk report.
- Break taxonomy mirrors real prime-brokerage / clearing workflows (qty/price tolerance checks, missing fills, duplicate fills).

---

## Technical design choices

**Break injection as a test harness:**  
Rather than relying on live data, I inject ground-truth-labeled faults at a configurable rate (default 8%). This lets me measure detection quality rigorously with precision/recall/F1 — the same framework used in anomaly detection research.

**Outer-join reconciliation:**  
The standard industry approach for OMS-vs-venue matching. Left-only → venue didn't confirm; right-only → internal book gap; both → field-level tolerance check.

**FIFO PnL:**  
Standard accounting treatment for trading books. FIFO lot tracking gives accurate realised PnL and correctly handles partial fills.

**Markouts as a fill-quality proxy:**  
Fill-vs-mid markout at t+1/5/15/30 min captures whether the desk paid up for adverse fills or captured spread effectively. Negative markout on buys = adverse selection.

**Venue scorecard:**  
Combines break rate (operational quality) with markout (economic quality) into a composite rank — directly relevant to smart order routing decisions.

---

## Questions I'd expect

**Q: How do you handle price tolerance in practice?**  
Real desks use instrument-specific tolerances (e.g., 0.5 cents for equities, $5 for futures, 1 bps for rates). My engine has a configurable `PRICE_TOL` per asset class.

**Q: What if a break is both a qty AND price mismatch?**  
The engine returns a pipe-delimited compound break string (e.g., `QTY_MISMATCH|PRICE_MISMATCH`) and counts the trade once in detection metrics.

**Q: How would you scale this to live trading?**  
Replace `simulate_trades` with a real-time FIX/FIXML feed consumer. Reconciliation runs on a streaming outer-join keyed on order ID + fill ID, with a configurable settlement lag (T+2 equities, T+1 crypto).

**Q: Why F1 as the headline metric?**  
Precision matters for ops workload (don't cry wolf), recall matters for risk (don't miss real breaks). F1 balances both — but in a risk context I'd weight recall more heavily, which I can tune via the threshold.
