"""
Tests for Desk Risk & Reconciliation Toolkit.

pytest quantitative-analyst/05_qa_desk_risk_recon/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from markouts import compute_markouts, venue_markout_summary
from position_tracker import compute_positions
from reconciliation import compute_detection_metrics, reconcile
from trade_simulator import simulate_trades
from venue_scorecard import build_scorecard


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sim_data():
    """Full simulation fixture shared across tests."""
    internal, venue, manifest = simulate_trades(seed=42, n_per_venue=100, break_rate=0.1)
    return internal, venue, manifest


@pytest.fixture(scope="module")
def recon_result(sim_data):
    internal, venue, _ = sim_data
    return reconcile(internal, venue)


@pytest.fixture(scope="module")
def markout_result(sim_data):
    internal, _, _ = sim_data
    return compute_markouts(internal, seed=42)


# ── Trade simulator tests ─────────────────────────────────────────────────────

class TestTradeSimulator:
    def test_returns_three_dataframes(self, sim_data):
        internal, venue, manifest = sim_data
        assert isinstance(internal, pd.DataFrame)
        assert isinstance(venue, pd.DataFrame)
        assert isinstance(manifest, pd.DataFrame)

    def test_internal_has_required_columns(self, sim_data):
        internal, _, _ = sim_data
        required = {"trade_id", "venue", "symbol", "side", "qty", "fill_price", "timestamp"}
        assert required.issubset(internal.columns)

    def test_break_manifest_has_required_columns(self, sim_data):
        _, _, manifest = sim_data
        assert {"trade_id", "break_type"}.issubset(manifest.columns)

    def test_break_types_are_valid(self, sim_data):
        _, _, manifest = sim_data
        valid = {"QTY_MISMATCH", "PRICE_MISMATCH", "MISSING_FILL_INTERNAL", "MISSING_FILL_VENUE"}
        actual = set(manifest["break_type"].unique())
        assert actual.issubset(valid)

    def test_no_negative_quantities(self, sim_data):
        internal, venue, _ = sim_data
        assert (internal["qty"] > 0).all()
        assert (venue["qty"] > 0).all()

    def test_sides_are_buy_or_sell(self, sim_data):
        internal, _, _ = sim_data
        assert set(internal["side"].unique()).issubset({"BUY", "SELL"})

    def test_venues_are_expected(self, sim_data):
        internal, _, _ = sim_data
        assert set(internal["venue"].unique()).issubset({"NASDAQ", "NYSE"})

    def test_reproducibility(self):
        int1, _, _ = simulate_trades(seed=99, n_per_venue=50)
        int2, _, _ = simulate_trades(seed=99, n_per_venue=50)
        pd.testing.assert_frame_equal(int1.reset_index(drop=True), int2.reset_index(drop=True))

    def test_break_injection_produces_breaks(self):
        """With high break_rate, manifest should not be empty."""
        _, _, manifest = simulate_trades(seed=1, n_per_venue=50, break_rate=0.5)
        assert len(manifest) > 0

    def test_zero_break_rate_produces_empty_manifest(self):
        _, _, manifest = simulate_trades(seed=1, n_per_venue=50, break_rate=0.0)
        assert len(manifest) == 0


# ── Reconciliation tests ──────────────────────────────────────────────────────

class TestReconciliation:
    def test_returns_dataframe(self, recon_result):
        assert isinstance(recon_result, pd.DataFrame)

    def test_has_is_break_column(self, recon_result):
        assert "is_break" in recon_result.columns
        assert recon_result["is_break"].dtype == bool

    def test_has_detected_break_column(self, recon_result):
        assert "detected_break" in recon_result.columns

    def test_clean_trades_flagged_clean(self, recon_result):
        """Non-break rows should have detected_break == 'CLEAN'."""
        clean = recon_result[~recon_result["is_break"]]
        assert (clean["detected_break"] == "CLEAN").all()

    def test_all_trade_ids_present(self, sim_data, recon_result):
        internal, venue, _ = sim_data
        all_ids = set(internal["trade_id"]).union(set(venue["trade_id"]))
        recon_ids = set(recon_result["trade_id"])
        assert all_ids == recon_ids

    def test_perfect_match_returns_all_clean(self):
        """If internal == venue, reconciliation should detect zero breaks."""
        internal, _, _ = simulate_trades(seed=5, n_per_venue=50, break_rate=0.0)
        recon = reconcile(internal, internal)
        assert recon["is_break"].sum() == 0

    def test_qty_mismatch_detected(self):
        """Manually inject a qty mismatch and confirm detection."""
        internal, venue, _ = simulate_trades(seed=7, n_per_venue=20, break_rate=0.0)
        # Modify venue row qty for the first trade
        tid = internal["trade_id"].iloc[0]
        venue = venue.copy()
        venue.loc[venue["trade_id"] == tid, "qty"] += 50
        recon = reconcile(internal, venue)
        detected_tid = recon[(recon["trade_id"] == tid) & recon["is_break"]]
        assert len(detected_tid) == 1
        assert "QTY_MISMATCH" in detected_tid["detected_break"].iloc[0]

    def test_price_mismatch_detected(self):
        """Manually inject a price mismatch and confirm detection."""
        internal, venue, _ = simulate_trades(seed=8, n_per_venue=20, break_rate=0.0)
        tid = internal["trade_id"].iloc[0]
        venue = venue.copy()
        venue.loc[venue["trade_id"] == tid, "fill_price"] += 1.00  # $1 off
        recon = reconcile(internal, venue)
        detected_tid = recon[(recon["trade_id"] == tid) & recon["is_break"]]
        assert len(detected_tid) == 1
        assert "PRICE_MISMATCH" in detected_tid["detected_break"].iloc[0]

    def test_missing_fill_venue_detected(self):
        """Trade in internal but not in venue → MISSING_FILL_VENUE."""
        internal, venue, _ = simulate_trades(seed=9, n_per_venue=20, break_rate=0.0)
        tid = internal["trade_id"].iloc[0]
        venue_trimmed = venue[venue["trade_id"] != tid].copy()
        recon = reconcile(internal, venue_trimmed)
        row = recon[recon["trade_id"] == tid]
        assert len(row) == 1
        assert row["detected_break"].iloc[0] == "MISSING_FILL_VENUE"

    def test_missing_fill_internal_detected(self):
        """Trade in venue but not in internal → MISSING_FILL_INTERNAL."""
        internal, venue, _ = simulate_trades(seed=10, n_per_venue=20, break_rate=0.0)
        tid = venue["trade_id"].iloc[0]
        internal_trimmed = internal[internal["trade_id"] != tid].copy()
        recon = reconcile(internal_trimmed, venue)
        row = recon[recon["trade_id"] == tid]
        assert len(row) == 1
        assert row["detected_break"].iloc[0] == "MISSING_FILL_INTERNAL"


# ── Detection metrics tests ───────────────────────────────────────────────────

class TestDetectionMetrics:
    def test_metrics_keys(self, recon_result, sim_data):
        _, _, manifest = sim_data
        metrics = compute_detection_metrics(recon_result, manifest)
        for k in ["precision", "recall", "f1", "tp", "fp", "fn"]:
            assert k in metrics

    def test_metrics_in_range(self, recon_result, sim_data):
        _, _, manifest = sim_data
        metrics = compute_detection_metrics(recon_result, manifest)
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_perfect_scenario_precision_recall_1(self):
        """When detected exactly matches actual breaks, P=R=F1=1."""
        # Create a minimal manifest and recon that agree perfectly
        manifest = pd.DataFrame({"trade_id": ["T001", "T002"], "break_type": ["QTY_MISMATCH", "PRICE_MISMATCH"]})
        recon = pd.DataFrame({
            "trade_id": ["T001", "T002", "T003"],
            "is_break": [True, True, False],
            "detected_break": ["QTY_MISMATCH", "PRICE_MISMATCH", "CLEAN"],
        })
        m = compute_detection_metrics(recon, manifest)
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0

    def test_no_breaks_scenario(self):
        """Zero injected breaks → no FN possible, FP drives precision down."""
        _, _, empty_manifest = simulate_trades(seed=55, n_per_venue=30, break_rate=0.0)
        internal, venue, _ = simulate_trades(seed=55, n_per_venue=30, break_rate=0.0)
        recon = reconcile(internal, venue)
        m = compute_detection_metrics(recon, empty_manifest)
        assert m["fn"] == 0

    def test_recall_nonzero_with_breaks(self, sim_data):
        """With injected breaks, recall > 0."""
        internal, venue, manifest = sim_data
        recon = reconcile(internal, venue)
        m = compute_detection_metrics(recon, manifest)
        assert m["recall"] > 0.0


# ── Position tracker tests ────────────────────────────────────────────────────

class TestPositionTracker:
    def test_returns_three_dataframes(self, sim_data):
        internal, _, _ = sim_data
        pos, pnl, limits = compute_positions(internal)
        assert isinstance(pos, pd.DataFrame)
        assert isinstance(pnl, pd.DataFrame)
        assert isinstance(limits, pd.DataFrame)

    def test_pos_has_required_columns(self, sim_data):
        internal, _, _ = sim_data
        pos, _, _ = compute_positions(internal)
        required = {"symbol", "venue", "net_position", "realised_pnl", "total_pnl"}
        assert required.issubset(pos.columns)

    def test_pnl_per_trade_count(self, sim_data):
        internal, _, _ = sim_data
        _, pnl, _ = compute_positions(internal)
        # Every fill should have a pnl row
        assert len(pnl) == len(internal)

    def test_buy_sell_zero_net(self):
        """Equal buys and sells of same qty → net position ≈ 0."""
        df = pd.DataFrame([
            {"trade_id": "T001", "venue": "NASDAQ", "symbol": "AAPL", "side": "BUY",
             "qty": 100, "fill_price": 215.0, "timestamp": pd.Timestamp("2026-12-04 10:00")},
            {"trade_id": "T002", "venue": "NASDAQ", "symbol": "AAPL", "side": "SELL",
             "qty": 100, "fill_price": 216.0, "timestamp": pd.Timestamp("2026-12-04 10:01")},
        ])
        pos, _, _ = compute_positions(df)
        aapl = pos[(pos["symbol"] == "AAPL") & (pos["venue"] == "NASDAQ")]
        assert aapl["net_position"].iloc[0] == 0

    def test_realised_pnl_fifo(self):
        """Buy 100 @ 200, sell 100 @ 210 → realised PnL = $1000."""
        df = pd.DataFrame([
            {"trade_id": "T001", "venue": "NYSE", "symbol": "SPY", "side": "BUY",
             "qty": 100, "fill_price": 200.0, "timestamp": pd.Timestamp("2026-12-04 10:00")},
            {"trade_id": "T002", "venue": "NYSE", "symbol": "SPY", "side": "SELL",
             "qty": 100, "fill_price": 210.0, "timestamp": pd.Timestamp("2026-12-04 10:01")},
        ])
        pos, pnl, _ = compute_positions(df)
        assert abs(pnl[pnl["side"] == "SELL"]["realised_pnl"].sum() - 1000.0) < 0.01


# ── Markout tests ─────────────────────────────────────────────────────────────

class TestMarkouts:
    def test_returns_dataframe(self, markout_result):
        assert isinstance(markout_result, pd.DataFrame)

    def test_has_markout_columns(self, markout_result):
        for h in [1, 5, 15, 30]:
            assert f"markout_{h}m_bps" in markout_result.columns

    def test_no_inf_values(self, markout_result):
        for col in markout_result.select_dtypes("number").columns:
            assert not (markout_result[col] == float("inf")).any()

    def test_venue_summary_shape(self, markout_result):
        summary = venue_markout_summary(markout_result)
        # Should have one row per (venue, side) combination
        assert len(summary) >= 1
        assert "venue" in summary.columns


# ── Venue scorecard tests ─────────────────────────────────────────────────────

class TestVenueScorecard:
    def test_returns_dataframe(self, sim_data, recon_result, markout_result):
        internal, _, _ = sim_data
        sc = build_scorecard(internal, recon_result, markout_result)
        assert isinstance(sc, pd.DataFrame)

    def test_has_all_venues(self, sim_data, recon_result, markout_result):
        internal, _, _ = sim_data
        sc = build_scorecard(internal, recon_result, markout_result)
        assert set(sc["venue"].unique()) == set(internal["venue"].unique())

    def test_has_score_column(self, sim_data, recon_result, markout_result):
        internal, _, _ = sim_data
        sc = build_scorecard(internal, recon_result, markout_result)
        assert "score" in sc.columns

    def test_break_rate_in_range(self, sim_data, recon_result, markout_result):
        internal, _, _ = sim_data
        sc = build_scorecard(internal, recon_result, markout_result)
        assert (sc["break_rate"] >= 0).all()
        assert (sc["break_rate"] <= 1).all()
