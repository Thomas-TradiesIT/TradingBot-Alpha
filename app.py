"""
app.py — Streamlit Dashboard
==============================
Lightweight real-time dashboard that reads from DuckDB.
Run separately from main.py:

    streamlit run app.py

Displays:
  1. Status banner: TRADING ACTIVE / SITTING OUT / HALTED
  2. ML Insights: probability score, feature importance bar chart
  3. Performance: historical log table, cumulative P&L curve
  4. Model info: version, accuracy, retrain history
"""

import json
from datetime import date

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

import database as db

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SPY Good Day Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom Styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .status-banner {
        padding: 1.2rem 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-bottom: 1.5rem;
    }
    .trading-active {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 2px solid #10b981;
        color: #6ee7b7;
    }
    .sitting-out {
        background: linear-gradient(135deg, #1e293b, #334155);
        border: 2px solid #64748b;
        color: #94a3b8;
    }
    .halted {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 2px solid #f87171;
        color: #fca5a5;
    }
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER & STATUS BANNER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("# 📈 SPY Good Day Bot")
st.caption(f"Dashboard · {date.today().strftime('%A, %B %d, %Y')}")

# Read current status from DB
status = db.get_state("status", "INITIALIZING")
probability = db.get_state("probability", "0.000")

# Render status banner
if "ACTIVE" in status.upper() or "TRADING" in status.upper():
    banner_class = "trading-active"
    status_icon = "🟢"
elif "HALT" in status.upper() or "DRAWDOWN" in status.upper():
    banner_class = "halted"
    status_icon = "🔴"
else:
    banner_class = "sitting-out"
    status_icon = "⚪"

st.markdown(
    f'<div class="status-banner {banner_class}">'
    f'{status_icon} {status}'
    f'</div>',
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# KEY METRICS ROW
# ═══════════════════════════════════════════════════════════════════════════════

col1, col2, col3, col4 = st.columns(4)

# Get latest daily log
daily_df = db.get_daily_log_df(limit=1)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Today's Probability</div>
        <div class="metric-value">{float(probability):.1%}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    today_pnl = 0.0
    if not daily_df.empty and daily_df.iloc[0]["pnl_dollars"] is not None:
        today_pnl = daily_df.iloc[0]["pnl_dollars"]
    pnl_color = "#10b981" if today_pnl >= 0 else "#ef4444"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Today's P&L</div>
        <div class="metric-value" style="color: {pnl_color}">${today_pnl:+,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    sod = 0.0
    if not daily_df.empty and daily_df.iloc[0]["sod_equity"] is not None:
        sod = daily_df.iloc[0]["sod_equity"]
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Account Equity</div>
        <div class="metric-value">${sod:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    strategy = "—"
    if not daily_df.empty and daily_df.iloc[0]["strategy_used"] is not None:
        strategy = daily_df.iloc[0]["strategy_used"]
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Strategy</div>
        <div class="metric-value" style="font-size: 1.4rem">{strategy}</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# ML INSIGHTS — Feature Importances
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("### 🧠 ML Insights — Feature Importances")

model_df = db.get_model_metadata()

if not model_df.empty:
    latest_model = model_df.iloc[0]

    mcol1, mcol2 = st.columns([2, 1])

    with mcol1:
        # Parse feature importances from JSON
        try:
            importances = json.loads(latest_model["feature_importances"])
            fi_df = pd.DataFrame(
                list(importances.items()),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=True)

            fig = go.Figure(go.Bar(
                x=fi_df["Importance"],
                y=fi_df["Feature"],
                orientation="h",
                marker=dict(
                    color=fi_df["Importance"],
                    colorscale=[[0, "#334155"], [0.5, "#3b82f6"], [1, "#06b6d4"]],
                ),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0e1117",
                plot_bgcolor="#0e1117",
                height=420,
                margin=dict(l=10, r=20, t=10, b=10),
                xaxis_title="Importance Score",
                yaxis_title="",
                font=dict(size=12),
            )
            st.plotly_chart(fig, use_container_width=True)
        except (json.JSONDecodeError, KeyError):
            st.info("Feature importances not yet available.")

    with mcol2:
        st.markdown("**Model Details**")
        st.metric("Version", f"v{latest_model.get('version', '?')}")
        acc = latest_model.get("accuracy", 0)
        f1 = latest_model.get("f1_score", 0)
        st.metric("CV Accuracy", f"{acc:.1%}" if acc else "—")
        st.metric("CV F1 Score", f"{f1:.3f}" if f1 else "—")
        st.metric("Training Samples", f"{latest_model.get('n_samples', '?'):,}")
        if latest_model.get("trained_at"):
            st.caption(f"Last trained: {str(latest_model['trained_at'])[:19]}")

else:
    st.info("No model has been trained yet. Start the bot with `python main.py`.")

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# PERFORMANCE — P&L Curve
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("### 💰 Performance — Cumulative P&L")

pnl_df = db.get_cumulative_pnl()

if not pnl_df.empty:
    fig_pnl = go.Figure()

    # Cumulative P&L line
    fig_pnl.add_trace(go.Scatter(
        x=pnl_df["trade_date"],
        y=pnl_df["cumulative_pnl"],
        mode="lines+markers",
        name="Cumulative P&L",
        line=dict(color="#06b6d4", width=2.5),
        marker=dict(size=5),
        fill="tozeroy",
        fillcolor="rgba(6, 182, 212, 0.1)",
        hovertemplate="<b>%{x}</b><br>Cumulative: $%{y:,.2f}<extra></extra>",
    ))

    # Daily P&L bars
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in pnl_df["pnl_dollars"]]
    fig_pnl.add_trace(go.Bar(
        x=pnl_df["trade_date"],
        y=pnl_df["pnl_dollars"],
        name="Daily P&L",
        marker_color=colors,
        opacity=0.5,
        hovertemplate="<b>%{x}</b><br>Daily: $%{y:,.2f}<extra></extra>",
    ))

    fig_pnl.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=350,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="P&L ($)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_pnl, use_container_width=True)
else:
    st.info("No P&L data yet. The bot will start logging after the first trading day.")

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# HISTORICAL LOG TABLE
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("### 📋 Daily Decision Log")

log_df = db.get_daily_log_df(limit=30)

if not log_df.empty:
    display_df = log_df[[
        "trade_date", "prediction", "probability", "actual_good_day",
        "strategy_used", "pnl_dollars", "halted", "notes",
    ]].copy()

    # Format columns for readability
    display_df["prediction"] = display_df["prediction"].map({1: "✅ TRADE", 0: "⏸️ SIT OUT"})
    display_df["actual_good_day"] = display_df["actual_good_day"].map(
        {1: "✅ YES", 0: "❌ NO", None: "⏳"}
    )
    display_df["probability"] = display_df["probability"].apply(
        lambda x: f"{x:.1%}" if x is not None else "—"
    )
    display_df["pnl_dollars"] = display_df["pnl_dollars"].apply(
        lambda x: f"${x:+,.2f}" if x is not None else "—"
    )
    display_df["halted"] = display_df["halted"].map({True: "🔴 YES", False: "—"})
    display_df.columns = [
        "Date", "Decision", "P(Good Day)", "Actual",
        "Strategy", "P&L", "Halted", "Notes",
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=min(len(display_df) * 38 + 40, 500),
    )

    # ── Accuracy Summary ─────────────────────────────────────────────────────
    valid = log_df.dropna(subset=["actual_good_day"])
    if len(valid) > 0:
        correct = (valid["prediction"] == valid["actual_good_day"]).sum()
        total = len(valid)
        acol1, acol2, acol3 = st.columns(3)
        acol1.metric("Prediction Accuracy", f"{correct}/{total} ({correct / total:.0%})")
        acol2.metric("Total Days Traded", f"{(valid['prediction'] == 1).sum()}")
        acol3.metric("Total P&L", f"${valid['pnl_dollars'].sum():+,.2f}")

else:
    st.info("No trading data recorded yet.")

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════

st.divider()
st.caption(
    "SPY Good Day Bot · Paper Trading Only · "
    "Not financial advice · Auto-refreshes on page reload"
)

# Auto-refresh every 60 seconds
st.markdown(
    '<meta http-equiv="refresh" content="60">',
    unsafe_allow_html=True,
)
