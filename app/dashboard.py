"""
Streamlit Dashboard — Desk Risk & Reconciliation Toolkit
=========================================================
streamlit run quantitative-analyst/05_qa_desk_risk_recon/app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent.parent / "shared"))

from plot_theme import COLORS, apply_plotly_theme  # noqa: E402
from reconciliation import compute_detection_metrics, reconcile  # noqa: E402
from trade_simulator import simulate_trades  # noqa: E402
from markouts import compute_markouts, venue_markout_summary  # noqa: E402
from position_tracker import compute_positions  # noqa: E402
from venue_scorecard import build_scorecard  # noqa: E402

OUTPUTS = ROOT / "outputs"


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Desk Risk & Recon Toolkit",
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    .stApp {{background-color: {COLORS['bg']}; color: {COLORS['text']};}}
    .metric-card {{
        background-color: {COLORS['panel']}; border-radius:8px; padding:16px;
        border-left:4px solid {COLORS['accent']};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏦 Desk Risk & Reconciliation Toolkit")
st.caption("Equities + crypto-label venues · NASDAQ / NYSE · Break detection · Position PnL · Venue scorecard")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Simulation Controls")
    n_per_venue = st.slider("Trades per venue", 50, 500, 300, 50)
    break_rate = st.slider("Break injection rate", 0.01, 0.30, 0.08, 0.01)
    seed = st.number_input("Random seed", value=42, step=1)
    run_btn = st.button("🔄 Re-run simulation", type="primary")

# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_data(show_spinner="Simulating & reconciling…")
def load_all(seed_: int, n_per_venue_: int, break_rate_: float):
    internal, venue_rpt, manifest = simulate_trades(
        seed=seed_, n_per_venue=n_per_venue_, break_rate=break_rate_
    )
    recon = reconcile(internal, venue_rpt)
    metrics = compute_detection_metrics(recon, manifest)
    pos_df, pnl_df, limit_df = compute_positions(internal)
    markout_df = compute_markouts(internal, seed=seed_)
    mko_summary = venue_markout_summary(markout_df)
    scorecard = build_scorecard(internal, recon, markout_df)
    return internal, venue_rpt, manifest, recon, metrics, pos_df, pnl_df, limit_df, markout_df, mko_summary, scorecard


if run_btn:
    st.cache_data.clear()

(
    internal, venue_rpt, manifest, recon, metrics,
    pos_df, pnl_df, limit_df,
    markout_df, mko_summary, scorecard,
) = load_all(int(seed), n_per_venue, break_rate)

# ── Top KPI strip ─────────────────────────────────────────────────────────────
st.markdown("---")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Internal Fills", f"{len(internal):,}")
c2.metric("Venue Fills", f"{len(venue_rpt):,}")
c3.metric("Injected Breaks", f"{len(manifest):,}")
c4.metric("Detected Breaks", f"{recon['is_break'].sum():,}")
c5.metric("Precision", f"{metrics['precision']:.3f}")
c6.metric("Recall", f"{metrics['recall']:.3f}")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_recon, tab_pnl, tab_markout, tab_scorecard, tab_data = st.tabs([
    "🔍 Reconciliation", "📊 Positions & PnL", "📈 Markouts", "🏆 Venue Scorecard", "📋 Raw Data"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Reconciliation
# ════════════════════════════════════════════════════════════════════════════
with tab_recon:
    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.subheader("Break Detection by Type")
        break_counts = (
            recon[recon["is_break"]]["detected_break"]
            .str.split("|")
            .explode()
            .value_counts()
            .reset_index()
        )
        break_counts.columns = ["break_type", "count"]
        fig = px.bar(
            break_counts, x="break_type", y="count",
            color_discrete_sequence=[COLORS["danger"]],
            title="Detected break distribution",
        )
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Detection Metrics")
        m = metrics
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=m["f1"],
            title={"text": "F1 Score", "font": {"color": COLORS["text"]}},
            gauge={
                "axis": {"range": [0, 1], "tickcolor": COLORS["muted"]},
                "bar": {"color": COLORS["accent"]},
                "bgcolor": COLORS["panel"],
                "threshold": {
                    "line": {"color": COLORS["good"], "width": 4},
                    "thickness": 0.75,
                    "value": 0.9,
                },
            },
            number={"font": {"color": COLORS["text"]}},
        ))
        fig2.update_layout(paper_bgcolor=COLORS["bg"], font=dict(color=COLORS["text"]))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown(
            f"**TP** {m['tp']} · **FP** {m['fp']} · **FN** {m['fn']}<br>"
            f"Precision **{m['precision']:.4f}** · Recall **{m['recall']:.4f}**",
            unsafe_allow_html=True,
        )

    # Confusion matrix-ish table
    st.subheader("Recon Report (first 100 breaks)")
    breaks_only = recon[recon["is_break"]].head(100)
    st.dataframe(
        breaks_only[["trade_id", "venue", "symbol", "detected_break", "int_qty", "ven_qty", "qty_diff", "int_price", "ven_price", "price_diff"]],
        use_container_width=True,
    )

    # Breaks by venue
    st.subheader("Breaks by Venue")
    byv = recon[recon["is_break"]].groupby("venue")["is_break"].sum().reset_index()
    byv.columns = ["venue", "break_count"]
    fig3 = px.bar(byv, x="venue", y="break_count", color="venue",
                  color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
                  title="Break count per venue")
    apply_plotly_theme(fig3)
    st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Positions & PnL
# ════════════════════════════════════════════════════════════════════════════
with tab_pnl:
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.subheader("Net Position by Symbol & Venue")
        fig4 = px.bar(
            pos_df, x="symbol", y="net_position", color="venue", barmode="group",
            color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
            title="End-of-day net positions",
        )
        apply_plotly_theme(fig4)
        st.plotly_chart(fig4, use_container_width=True)

    with col_p2:
        st.subheader("Total PnL by Symbol")
        fig5 = px.bar(
            pos_df.groupby("symbol")[["realised_pnl", "unrealised_pnl"]].sum().reset_index(),
            x="symbol", y=["realised_pnl", "unrealised_pnl"], barmode="stack",
            color_discrete_sequence=[COLORS["good"], COLORS["accent2"]],
            title="Realised + Unrealised PnL",
        )
        apply_plotly_theme(fig5)
        st.plotly_chart(fig5, use_container_width=True)

    # Cumulative PnL over trades
    st.subheader("Cumulative Realised PnL (trade order)")
    pnl_df_sorted = pnl_df.sort_values("timestamp")
    pnl_df_sorted["cum_pnl"] = pnl_df_sorted["realised_pnl"].cumsum()
    fig6 = px.line(
        pnl_df_sorted, x=range(len(pnl_df_sorted)), y="cum_pnl", color="venue",
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
        title="Cumulative realised PnL by venue (trade index)",
        labels={"x": "Trade #", "cum_pnl": "Cumulative PnL ($)"},
    )
    apply_plotly_theme(fig6)
    st.plotly_chart(fig6, use_container_width=True)

    if len(limit_df) > 0:
        st.warning(f"⚠️ {len(limit_df)} inventory limit breach(es) detected!")
        st.dataframe(limit_df, use_container_width=True)
    else:
        st.success("✅ No inventory limit breaches detected.")

    st.subheader("Position Summary Table")
    st.dataframe(
        pos_df[["symbol", "venue", "net_position", "avg_cost", "mark_price", "realised_pnl", "unrealised_pnl", "total_pnl", "limit_breach"]],
        use_container_width=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Markouts
# ════════════════════════════════════════════════════════════════════════════
with tab_markout:
    st.subheader("Average Markout (bps) by Venue & Side")
    fig7 = px.bar(
        mko_summary.melt(
            id_vars=["venue", "side"],
            value_vars=["markout_1m_bps", "markout_5m_bps", "markout_15m_bps", "markout_30m_bps"],
            var_name="horizon", value_name="markout_bps",
        ),
        x="horizon", y="markout_bps", color="venue", facet_col="side", barmode="group",
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
        title="Fill vs mid markout at 1 / 5 / 15 / 30 min horizons",
    )
    apply_plotly_theme(fig7)
    st.plotly_chart(fig7, use_container_width=True)

    st.subheader("Markout Distribution (5-min, bps)")
    fig8 = px.histogram(
        markout_df, x="markout_5m_bps", color="venue", nbins=50, barmode="overlay",
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
        title="Distribution of 5-min markouts",
    )
    apply_plotly_theme(fig8)
    st.plotly_chart(fig8, use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.subheader("Markout by Symbol (5 min avg, bps)")
        sym_mko = (
            markout_df.groupby("symbol")["markout_5m_bps"]
            .mean()
            .reset_index()
            .sort_values("markout_5m_bps")
        )
        fig9 = px.bar(
            sym_mko, x="symbol", y="markout_5m_bps",
            color_discrete_sequence=[COLORS["accent"]],
            title="Avg 5-min markout by symbol (bps)",
        )
        apply_plotly_theme(fig9)
        st.plotly_chart(fig9, use_container_width=True)
    with col_m2:
        st.dataframe(mko_summary, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — Venue Scorecard
# ════════════════════════════════════════════════════════════════════════════
with tab_scorecard:
    st.subheader("Venue Scorecard")

    # Radar / bar chart of key metrics
    fig10 = px.bar(
        scorecard, x="venue",
        y=["break_rate", "avg_spread_bps"],
        barmode="group",
        color_discrete_sequence=[COLORS["danger"], COLORS["warn"]],
        title="Break Rate & Avg Spread (bps) by Venue",
    )
    apply_plotly_theme(fig10)
    st.plotly_chart(fig10, use_container_width=True)

    fig11 = px.bar(
        scorecard, x="venue",
        y=["markout_1m_bps", "markout_5m_bps", "markout_15m_bps", "markout_30m_bps"],
        barmode="group",
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["good"], COLORS["warn"]],
        title="Venue Markouts by Horizon (bps)",
    )
    apply_plotly_theme(fig11)
    st.plotly_chart(fig11, use_container_width=True)

    st.subheader("Composite Venue Ranking")
    sc_display = scorecard[["venue", "fill_count", "break_count", "break_rate",
                              "avg_spread_bps", "markout_5m_bps", "score", "overall_rank"]]
    st.dataframe(sc_display, use_container_width=True)

    best_venue = scorecard.iloc[0]["venue"]
    st.info(f"🏆 Best venue by composite score: **{best_venue}**")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — Raw Data
# ════════════════════════════════════════════════════════════════════════════
with tab_data:
    sections = {
        "Internal Book": internal,
        "Venue Report": venue_rpt,
        "Break Manifest (ground truth)": manifest,
        "Full Recon Report": recon,
    }
    for label, df in sections.items():
        with st.expander(f"{label} ({len(df):,} rows)"):
            st.dataframe(df.head(200), use_container_width=True)

st.markdown("---")
st.caption("Desk Risk & Recon Toolkit · QA5 · NYU 2027 Portfolio")
