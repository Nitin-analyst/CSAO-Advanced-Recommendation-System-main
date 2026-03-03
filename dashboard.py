# =============================================================================
#  Add-On Lift Studio — CSAO Recommendation System (Hackathon v4, “not-the-same”)
#  Run with:  streamlit run dashboard.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
import random
from datetime import datetime

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Add-On Lift Studio — Zomathon 2026",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Brand + Themes (✅ Midnight + ✅ Light/White theme)
# -----------------------------------------------------------------------------
BRAND_RED = "#E23744"
BRAND_DARKRED = "#B02030"

THEMES = {
    "Midnight Neon": {
        "bg": "#070B16",
        "panel": "#0C1328",
        "card": "#0A1226",
        "text": "#EAF0FF",
        "muted": "#9FB0D9",
        "grid": "rgba(255,255,255,0.08)",
        "plot_bg": "#070B16",
        "accent": "rgba(226,55,68,0.18)",
        "shadow": "rgba(0,0,0,0.18)",
        "hero_rad1": "rgba(226,55,68,0.25)",
        "hero_rad2": "rgba(122,92,255,0.20)",
    },
    "Ivory Minimal (Light)": {
        "bg": "#F7F8FC",
        "panel": "#FFFFFF",
        "card": "#FFFFFF",
        "text": "#0B1220",
        "muted": "#5A647B",
        "grid": "rgba(15,23,42,0.10)",
        "plot_bg": "#FFFFFF",
        "accent": "rgba(226,55,68,0.10)",
        "shadow": "rgba(10,20,40,0.08)",
        "hero_rad1": "rgba(226,55,68,0.14)",
        "hero_rad2": "rgba(122,92,255,0.10)",
    },
}

# -----------------------------------------------------------------------------
# Mock catalogue
# -----------------------------------------------------------------------------
ITEM_CATALOGUE = [
    {"item_id": "BEV001", "name": "Masala Chai",         "category": "Beverage", "price": 49,  "margin": 0.42, "popularity": 0.91},
    {"item_id": "BEV002", "name": "Cold Coffee",         "category": "Beverage", "price": 89,  "margin": 0.38, "popularity": 0.85},
    {"item_id": "BEV003", "name": "Fresh Lime Soda",     "category": "Beverage", "price": 59,  "margin": 0.40, "popularity": 0.78},
    {"item_id": "DES001", "name": "Gulab Jamun (2 pcs)", "category": "Dessert",  "price": 69,  "margin": 0.45, "popularity": 0.88},
    {"item_id": "DES002", "name": "Chocolate Brownie",   "category": "Dessert",  "price": 99,  "margin": 0.50, "popularity": 0.82},
    {"item_id": "DES003", "name": "Rasmalai",            "category": "Dessert",  "price": 79,  "margin": 0.47, "popularity": 0.76},
    {"item_id": "SID001", "name": "Garlic Naan",         "category": "Side",     "price": 39,  "margin": 0.30, "popularity": 0.80},
    {"item_id": "SID002", "name": "Papad Basket",        "category": "Side",     "price": 29,  "margin": 0.35, "popularity": 0.72},
    {"item_id": "SID003", "name": "Raita",               "category": "Side",     "price": 49,  "margin": 0.28, "popularity": 0.68},
    {"item_id": "SID004", "name": "Masala Fries",        "category": "Side",     "price": 79,  "margin": 0.33, "popularity": 0.74},
]

MODEL_METRICS = {
    "NDCG@5":         {"model": 0.74, "baseline": 0.51},
    "Precision@5":    {"model": 0.61, "baseline": 0.38},
    "AUC-ROC":        {"model": 0.81, "baseline": 0.61},
    "MRR@5":          {"model": 0.68, "baseline": 0.44},
    "Cold-Start P@5": {"model": 0.43, "baseline": 0.29},
}

# A/B sim
np.random.seed(42)
AB_DAYS = list(range(1, 15))
AB_DATA = pd.DataFrame({
    "Day": AB_DAYS,
    "Control_CTR":    [7.8 + np.random.uniform(-0.3, 0.3) for _ in AB_DAYS],
    "Treatment_CTR":  [9.4 + np.random.uniform(-0.2, 0.4) + d * 0.03 for d in range(len(AB_DAYS))],
    "Control_AOV":    [340 + np.random.uniform(-8, 8)  for _ in AB_DAYS],
    "Treatment_AOV":  [361 + np.random.uniform(-6, 6)  + d * 0.4 for d in range(len(AB_DAYS))],
})

LATENCY_COMPONENTS = {
    "Edge + Auth":          6,
    "Feature Store":        3,
    "Candidate Gen":        2,
    "Feature Build":        6,
    "LightGBM Inference":  14,
    "Re-rank + Response":   4,
}

KPI_SCENARIOS = pd.DataFrame({
    "Scenario":      ["Conservative", "Base Case", "Optimistic"],
    "AOV_Lift_INR":  [12, 20, 28],
    "CTR_Lift_pct":  [8,  15,  22],
    "CTO_Lift_pct":  [3,   5,   8],
    "Daily_Rev_INR": [420_000, 700_000, 980_000],
})

# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
if "theme_name" not in st.session_state:
    st.session_state.theme_name = "Ivory Minimal (Light)"  # ✅ default light
if "rec_history" not in st.session_state:
    st.session_state.rec_history = []
if "feedback" not in st.session_state:
    st.session_state.feedback = []

T = THEMES[st.session_state.theme_name]

# -----------------------------------------------------------------------------
# CSS (works for both themes)
# -----------------------------------------------------------------------------
st.markdown(f"""
<style>
  .stApp {{
    background: {T["bg"]};
    color: {T["text"]};
  }}

  section[data-testid="stSidebar"] {{
    background: {T["panel"]};
    border-right: 1px solid {T["grid"]};
  }}
  section[data-testid="stSidebar"] * {{
    color: {T["text"]} !important;
  }}

  /* Header capsule */
  .hero {{
    background:
      radial-gradient(1200px circle at 10% 0%, {T["hero_rad1"]}, transparent 45%),
      radial-gradient(900px circle at 90% 15%, {T["hero_rad2"]}, transparent 50%),
      linear-gradient(135deg, {T["panel"]} 0%, rgba(11,18,32,0.06) 100%);
    border: 1px solid {T["grid"]};
    border-radius: 20px;
    padding: 22px 24px;
    margin-bottom: 14px;
  }}
  .hero h1 {{
    margin: 0;
    font-size: 26px;
    letter-spacing: 0.2px;
  }}
  .hero p {{
    margin: 8px 0 0 0;
    font-size: 13px;
    color: {T["muted"]};
  }}

  /* Cards */
  .card {{
    background: {T["card"]};
    border: 1px solid {T["grid"]};
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 10px 24px {T["shadow"]};
  }}
  .subtle {{
    color: {T["muted"]};
    font-size: 12px;
  }}

  /* Recommendation tile */
  .tile {{
    background: {T["card"]};
    border: 1px solid {T["grid"]};
    border-radius: 16px;
    padding: 12px 14px;
    margin-bottom: 10px;
    position: relative;
    overflow: hidden;
  }}
  .tile:before {{
    content: "";
    position:absolute;
    left:0; top:0; bottom:0;
    width: 5px;
    background: linear-gradient(180deg, {BRAND_RED}, {BRAND_DARKRED});
  }}
  .tile-title {{
    font-weight: 800;
    font-size: 15px;
  }}
  .chip {{
    display:inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    background: {T["accent"]};
    border: 1px solid rgba(226,55,68,0.22);
    color: {T["text"]};
    font-size: 12px;
    margin-right: 6px;
    margin-top: 6px;
  }}

  div[data-testid="stDataFrame"] {{
    border: 1px solid {T["grid"]};
    border-radius: 14px;
    overflow: hidden;
  }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Compatibility: avoid pyarrow crash on some machines
# -----------------------------------------------------------------------------
def safe_table(df: pd.DataFrame, *, height: int = 320):
    try:
        import pyarrow  # noqa: F401
        st.dataframe(df, use_container_width=True, hide_index=True, height=height)
    except Exception:
        st.table(df.head(50))

# -----------------------------------------------------------------------------
# Helper logic
# -----------------------------------------------------------------------------
def _sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))

def score_items(user_features: dict, explore: float, margin_weight: float, price_sensitivity: float) -> pd.DataFrame:
    items = pd.DataFrame(ITEM_CATALOGUE).copy()

    bev_pref = float(user_features.get("beverage_preference_score", 0.5))
    des_pref = float(user_features.get("dessert_preference_score", 0.5))
    cart_val = float(user_features.get("cart_value", 300))
    hour     = int(user_features.get("hour_of_day", 13))
    freq     = int(user_features.get("order_frequency_30d", 5))

    is_cold = freq < 2
    rng = np.random.RandomState(100 + hour + int(cart_val) + freq)

    scores = []
    for _, r in items.iterrows():
        price_ratio = r["price"] / max(cart_val, 1)
        affordable = 1 - min(price_ratio * price_sensitivity, 1)

        if r["category"] == "Beverage":
            pref = bev_pref
        elif r["category"] == "Dessert":
            pref = des_pref
        else:
            pref = 0.45

        dinner_boost = 0.12 if (hour >= 19 and r["category"] in ["Dessert", "Beverage"]) else 0.0
        lunch_boost  = 0.08 if (11 <= hour <= 15 and r["category"] == "Beverage") else 0.0

        if is_cold:
            base = 0.78 * r["popularity"] + 0.22 * r["margin"]
            s = base + rng.uniform(0, 0.08)
        else:
            base = (
                0.36 * r["popularity"]
                + (0.18 + 0.22 * margin_weight) * r["margin"]
                + 0.22 * pref
                + 0.14 * affordable
                + dinner_boost
                + lunch_boost
            )
            s = _sigmoid(3.2 * (base - 0.45))

        if rng.uniform(0, 1) < explore:
            s += rng.uniform(-0.06, 0.10)

        scores.append(float(np.clip(s, 0, 1)))

    items["score"] = np.round(scores, 3)
    return items.sort_values("score", ascending=False).reset_index(drop=True)

def pick_topk_diverse(scored: pd.DataFrame, k: int = 5, per_cat_cap: int = 2) -> pd.DataFrame:
    chosen, cat_count = [], {}
    for _, r in scored.iterrows():
        cat = r["category"]
        if cat_count.get(cat, 0) >= per_cat_cap:
            continue
        chosen.append(r)
        cat_count[cat] = cat_count.get(cat, 0) + 1
        if len(chosen) >= k:
            break
    return pd.DataFrame(chosen).reset_index(drop=True)

def explain_reason(row: pd.Series, ctx: dict) -> str:
    reasons = []
    if row["category"] == "Beverage" and ctx["bev_pref"] >= 0.55:
        reasons.append("aligned with beverage taste")
    if row["category"] == "Dessert" and ctx["des_pref"] >= 0.55:
        reasons.append("aligned with dessert taste")
    if ctx["hour"] >= 19 and row["category"] in ["Dessert", "Beverage"]:
        reasons.append("evening intent boost")
    if row["margin"] >= 0.45:
        reasons.append("strong margin")
    if row["price"] <= max(60, 0.20 * ctx["cart"]):
        reasons.append("good price vs cart")
    if row["popularity"] >= 0.82:
        reasons.append("high demand item")
    if not reasons:
        reasons = ["balanced mix of demand + price + business value"]
    return " • ".join(reasons[:3])

def kpi_strip():
    st.markdown(
        f"""
        <div class="card" style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;">
            <div>
              <div class="subtle">Stack</div>
              <div style="font-weight:900;font-size:18px;">Candidates → LightGBM → Rerank</div>
            </div>
            <div>
              <div class="subtle">Online P95</div>
              <div style="font-weight:900;font-size:18px;">~{sum(LATENCY_COMPONENTS.values())}ms</div>
            </div>
            <div>
              <div class="subtle">Lift (Precision@5)</div>
              <div style="font-weight:900;font-size:18px;">+61%</div>
            </div>
            <div>
              <div class="subtle">Cold-Start Router</div>
              <div style="font-weight:900;font-size:18px;">ON</div>
            </div>
            <div>
              <div class="subtle">Build</div>
              <div style="font-weight:900;font-size:18px;">v4</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🤖 Intelligent cart Optimization")
    st.caption("Zomathon 2026 · Hackathon build v4")
    st.markdown("---")

    # ✅ Theme selector (now includes Light/White)
    st.session_state.theme_name = st.selectbox(
        "Theme",
        list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state.theme_name),
        key="theme_select_v4",
    )

    page = st.radio(
        "Pages",
        [
            "📌 Overview",
            "🎯 Live Recommender",
            "🧩 Optimizer Studio (NEW)",
            "🧪 Experiment Lab",
            "🧊 Cold-Start Router",
            "⏱️ Latency & Ops",
            "🗂️ Catalogue",
            "🗣️ Feedback Loop (NEW)",
            "🕒 Run History",
        ],
        key="nav_v4",
    )

    st.markdown("---")
    st.caption("Diversity cap: ≤2 per category")
    st.caption("Exploration: epsilon-style noise")
    st.caption("Business knobs: margin / price sensitivity")

# IMPORTANT: refresh T after selector
T = THEMES[st.session_state.theme_name]

# -----------------------------------------------------------------------------
# Hero
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🤖 Cart Super Add-On (CSAO) — Add-On Lift Studio</h1>
      <p>Demo-first recommender with business knobs, exploration, feedback signals, and ops views.</p>
    </div>
    """,
    unsafe_allow_html=True
)
kpi_strip()

# =============================================================================
# PAGE: Overview
# =============================================================================
if page == "📌 Overview":
    st.markdown("### 📌 What this demo shows")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**Recommendation path**")
        st.write("• Candidate shortlist\n• Context scoring\n• Diversity cap\n• Explainable reasons")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**Business controls**")
        st.write("• Margin weight (profit)\n• Price sensitivity (affordability)\n• Exploration (bandit-ready)")
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**Judge-friendly**")
        st.write("• A/B graphs\n• KPI translation\n• Ops latency\n• Feedback loop page")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### 📊 Quick metric snapshot")
    metrics = list(MODEL_METRICS.keys())
    model_vals = [MODEL_METRICS[m]["model"] for m in metrics]
    base_vals  = [MODEL_METRICS[m]["baseline"] for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="CSAO (v4)", x=metrics, y=model_vals))
    fig.add_trace(go.Bar(name="Baseline", x=metrics, y=base_vals))
    fig.update_layout(
        barmode="group",
        height=380,
        yaxis=dict(range=[0, 1.0], title="Score", gridcolor=T["grid"]),
        paper_bgcolor=T["plot_bg"],
        plot_bgcolor=T["plot_bg"],
        font=dict(color=T["text"]),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: Live Recommender
# =============================================================================
elif page == "🎯 Live Recommender":
    st.markdown("### 🎯 Live Recommender")
    st.caption("Change user/cart context + business knobs → Top-5 add-ons + reasons + export + like/dislike.")

    left, right = st.columns([1, 1.6], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Inputs")

        cart_value  = st.slider("Cart Value (₹)", 100, 1200, 350, 50, key="cart_v4")
        num_items   = st.slider("Items in Cart", 1, 8, 2, key="items_v4")
        hour_of_day = st.slider("Hour of Day", 6, 23, 13, key="hour_v4")
        order_freq  = st.slider("Orders in Last 30 Days", 0, 20, 5, key="freq_v4")
        bev_pref    = st.slider("Beverage Preference", 0.0, 1.0, 0.6, 0.05, key="bev_v4")
        des_pref    = st.slider("Dessert Preference", 0.0, 1.0, 0.4, 0.05, key="des_v4")

        st.markdown("#### Business knobs (NEW)")
        margin_weight = st.slider("Margin Weight", 0.0, 1.0, 0.55, 0.05, key="mw_v4")
        price_sens    = st.slider("Price Sensitivity", 0.6, 1.6, 1.0, 0.1, key="ps_v4")
        explore       = st.slider("Exploration (ε)", 0.0, 0.35, 0.08, 0.01, key="ex_v4")

        show_why = st.toggle("Show reasons", value=True, key="why_v4")
        run = st.button("🚀 Generate Top-5", type="primary", use_container_width=True, key="run_v4")

        is_cold = order_freq < 2
        if is_cold:
            st.warning("Cold-start routing: popularity+margin heavy")
        else:
            st.success("Warm user scoring: preferences + affordability + intent")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Output")

        if run:
            with st.spinner("Scoring candidates…"):
                time.sleep(0.25)

            scored = score_items(
                {
                    "cart_value": cart_value,
                    "num_items_in_cart": num_items,
                    "hour_of_day": hour_of_day,
                    "order_frequency_30d": order_freq,
                    "beverage_preference_score": bev_pref,
                    "dessert_preference_score": des_pref,
                },
                explore=explore,
                margin_weight=margin_weight,
                price_sensitivity=price_sens,
            )

            recs = pick_topk_diverse(scored, k=5, per_cat_cap=2)

            ctx = {"cart": cart_value, "hour": hour_of_day, "bev_pref": bev_pref, "des_pref": des_pref}
            emoji = {"Beverage": "🥤", "Dessert": "🍮", "Side": "🍟"}

            out_rows = []
            for i, row in recs.iterrows():
                reason = explain_reason(row, ctx)
                out_rows.append({
                    "rank": i + 1,
                    "item_id": row["item_id"],
                    "name": row["name"],
                    "category": row["category"],
                    "price": int(row["price"]),
                    "margin": round(float(row["margin"]), 2),
                    "popularity": round(float(row["popularity"]), 2),
                    "score": float(row["score"]),
                    "why": reason,
                })

                st.markdown(
                    f"""
                    <div class="tile">
                      <div class="tile-title">#{i+1} {emoji.get(row["category"], "🍽️")} {row["name"]}</div>
                      <div>
                        <span class="chip">{row["category"]}</span>
                        <span class="chip">₹{int(row["price"])}</span>
                        <span class="chip">Margin {int(row["margin"]*100)}%</span>
                        <span class="chip">Score {row["score"]:.3f}</span>
                      </div>
                      {"<div class='subtle' style='margin-top:8px;'><b>Why:</b> " + reason + "</div>" if show_why else ""}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            sim_lat = random.randint(20, 38)
            st.markdown(f"**Simulated end-to-end latency:** `{sim_lat}ms`")

            out_df = pd.DataFrame(out_rows)

            st.markdown("#### Quick feedback (NEW)")
            fb_cols = st.columns(5)
            for idx, col in enumerate(fb_cols):
                with col:
                    if idx < len(out_rows):
                        name = out_rows[idx]["name"]
                        like = st.button("👍", key=f"like_{idx}_{datetime.now().timestamp()}")
                        dislike = st.button("👎", key=f"dislike_{idx}_{datetime.now().timestamp() + 1}")

                        if like:
                            st.session_state.feedback.insert(0, {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "item": name, "signal": "like"})
                        if dislike:
                            st.session_state.feedback.insert(0, {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "item": name, "signal": "dislike"})
                        st.caption(f"{idx+1}. {name[:14]}{'…' if len(name) > 14 else ''}")

            st.download_button(
                "⬇️ Export (CSV)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="addon_lift_recs.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.session_state.rec_history.insert(0, {
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "cart_value": cart_value,
                "hour": hour_of_day,
                "order_freq": order_freq,
                "bev_pref": bev_pref,
                "des_pref": des_pref,
                "margin_weight": margin_weight,
                "price_sens": price_sens,
                "explore": explore,
                "top1": out_rows[0]["name"] if out_rows else None,
                "lat_ms": sim_lat,
            })
            st.session_state.rec_history = st.session_state.rec_history[:8]

            st.markdown("#### Result table")
            safe_table(out_df, height=260)

        else:
            st.info("Set inputs → click **Generate Top-5**")

        st.markdown("</div>", unsafe_allow_html=True)

# =============================================================================
# PAGE: Optimizer Studio (NEW)
# =============================================================================
elif page == "🧩 Optimizer Studio (NEW)":
    st.markdown("### 🧩 Optimizer Studio (NEW)")
    st.caption("Simulate profit vs conversion tradeoffs using knobs (margin weight & price sensitivity).")

    cA, cB = st.columns([1, 1.4], gap="large")
    with cA:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Scenario inputs")
        cart_value = st.slider("Cart Value (₹)", 150, 1200, 400, 50, key="opt_cart")
        hour = st.slider("Hour", 6, 23, 20, key="opt_hour")
        freq = st.slider("Orders last 30d", 0, 20, 3, key="opt_freq")
        bev = st.slider("Beverage pref", 0.0, 1.0, 0.55, 0.05, key="opt_bev")
        des = st.slider("Dessert pref", 0.0, 1.0, 0.55, 0.05, key="opt_des")
        explore = st.slider("Exploration (ε)", 0.0, 0.30, 0.05, 0.01, key="opt_ex")

        st.markdown("#### Sweep ranges")
        mw_min, mw_max = st.slider("Margin Weight range", 0.0, 1.0, (0.1, 0.9), 0.05, key="mw_rng")
        ps_min, ps_max = st.slider("Price Sens range", 0.6, 1.6, (0.8, 1.4), 0.1, key="ps_rng")

        run = st.button("🔁 Run sweep", type="primary", use_container_width=True, key="opt_run")
        st.markdown("</div>", unsafe_allow_html=True)

    with cB:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Output: Pareto-style view")

        if run:
            grid = []
            mw_vals = np.round(np.linspace(mw_min, mw_max, 9), 2)
            ps_vals = np.round(np.linspace(ps_min, ps_max, 7), 2)

            base_ctx = {
                "cart_value": cart_value,
                "hour_of_day": hour,
                "order_frequency_30d": freq,
                "beverage_preference_score": bev,
                "dessert_preference_score": des,
            }

            for mw in mw_vals:
                for ps in ps_vals:
                    scored = score_items(base_ctx, explore=explore, margin_weight=float(mw), price_sensitivity=float(ps))
                    top = pick_topk_diverse(scored, k=5, per_cat_cap=2)

                    conv_proxy = float(top["score"].mean())
                    profit_proxy = float((top["price"] * top["margin"]).sum())

                    grid.append({
                        "margin_weight": float(mw),
                        "price_sens": float(ps),
                        "conv_proxy": round(conv_proxy, 3),
                        "profit_proxy": round(profit_proxy, 1),
                    })

            sweep = pd.DataFrame(grid)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=sweep["conv_proxy"],
                y=sweep["profit_proxy"],
                mode="markers",
                text=[f"mw={r.margin_weight}, ps={r.price_sens}" for r in sweep.itertuples(index=False)],
                name="configs"
            ))
            fig.update_layout(
                height=420,
                xaxis=dict(title="Conversion proxy (avg score)", gridcolor=T["grid"]),
                yaxis=dict(title="Profit proxy (Σ price×margin)", gridcolor=T["grid"]),
                paper_bgcolor=T["plot_bg"],
                plot_bgcolor=T["plot_bg"],
                font=dict(color=T["text"]),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Sweep table")
            safe_table(sweep.sort_values(["profit_proxy", "conv_proxy"], ascending=False).head(20), height=280)
        else:
            st.info("Pick sweep ranges → click **Run sweep**")

        st.markdown("</div>", unsafe_allow_html=True)

# =============================================================================
# PAGE: Experiment Lab
# =============================================================================
elif page == "🧪 Experiment Lab":
    st.markdown("### 🧪 Experiment Lab (14-day A/B simulation)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duration", "14 days")
    c2.metric("Users / arm", "~400K")
    c3.metric("CTR lift", "+1.6pp", "8.0% → 9.6%")
    c4.metric("AOV lift", "+₹21", "₹340 → ₹361")

    t1, t2 = st.tabs(["📈 CTR", "💵 AOV"])
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=AB_DATA["Day"], y=AB_DATA["Control_CTR"], mode="lines+markers", name="Control"))
        fig.add_trace(go.Scatter(x=AB_DATA["Day"], y=AB_DATA["Treatment_CTR"], mode="lines+markers", name="Treatment", fill="tonexty"))
        fig.update_layout(
            height=380,
            xaxis=dict(title="Day", gridcolor=T["grid"]),
            yaxis=dict(title="CTR (%)", gridcolor=T["grid"]),
            paper_bgcolor=T["plot_bg"], plot_bgcolor=T["plot_bg"],
            font=dict(color=T["text"]),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

    with t2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=AB_DATA["Day"], y=AB_DATA["Control_AOV"], mode="lines+markers", name="Control"))
        fig.add_trace(go.Scatter(x=AB_DATA["Day"], y=AB_DATA["Treatment_AOV"], mode="lines+markers", name="Treatment", fill="tonexty"))
        fig.update_layout(
            height=380,
            xaxis=dict(title="Day", gridcolor=T["grid"]),
            yaxis=dict(title="AOV (₹)", gridcolor=T["grid"]),
            paper_bgcolor=T["plot_bg"], plot_bgcolor=T["plot_bg"],
            font=dict(color=T["text"]),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: Cold-Start Router
# =============================================================================
elif page == "🧊 Cold-Start Router":
    st.markdown("### 🧊 Cold-Start Router")
    st.caption("Shows routing logic + expected quality bands (demo view).")

    c1, c2, c3 = st.columns(3)
    c1.metric("Cold users", "22%", "freq < 2")
    c2.metric("Cold P@5", "0.43", "vs warm 0.61")
    c3.metric("Fallback modes", "3", "category / global / inferred")

    st.markdown("#### Routing cascade (visual)")
    tiers = ["New user + cart signal", "New user no cart", "Incomplete profile"]
    strategies = ["Category heuristic", "Global popularity+margin", "Preference inference → pseudo-features"]
    p5 = [0.43, 0.36, 0.40]

    fig = go.Figure()
    for t, s, p in zip(tiers, strategies, p5):
        fig.add_trace(go.Bar(x=[t], y=[p], hovertext=s, text=[f"P@5={p}"], textposition="outside"))
    fig.add_hline(y=0.61, line_dash="dash", annotation_text="Warm user P@5=0.61")
    fig.update_layout(
        height=360,
        yaxis=dict(range=[0, 0.75], title="Precision@5", gridcolor=T["grid"]),
        paper_bgcolor=T["plot_bg"], plot_bgcolor=T["plot_bg"],
        font=dict(color=T["text"]),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: Latency & Ops
# =============================================================================
elif page == "⏱️ Latency & Ops":
    st.markdown("### ⏱️ Latency & Ops")
    st.caption("Breakdown of P95 budget + operational notes for judges.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        labels = list(LATENCY_COMPONENTS.keys())
        vals = list(LATENCY_COMPONENTS.values())
        fig = go.Figure(go.Pie(labels=labels, values=vals, hole=0.55))
        fig.update_layout(
            height=420,
            paper_bgcolor=T["plot_bg"],
            font=dict(color=T["text"]),
            annotations=[dict(text=f"~{sum(vals)}ms<br>Total", x=0.5, y=0.5, showarrow=False, font_size=18)]
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Ops checklist (demo)")
        st.write(
            "• Feature store cache hit-rate\n"
            "• Circuit breaker to popularity baseline\n"
            "• Logging: request_id + topK + score stats\n"
            "• Guardrails: diversity cap + price sanity\n"
            "• Shadow mode for new models"
        )
        st.markdown("</div>", unsafe_allow_html=True)

# =============================================================================
# PAGE: Catalogue
# =============================================================================
elif page == "🗂️ Catalogue":
    st.markdown("### 🗂️ Catalogue")
    st.caption("Search + filter + sort catalogue. (Uses safe table wrapper to avoid pyarrow crash.)")

    df = pd.DataFrame(ITEM_CATALOGUE)

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
    q = c1.text_input("Search name", value="", key="cat_q_v4")
    cat = c2.selectbox("Category", ["All"] + sorted(df["category"].unique().tolist()), key="cat_cat_v4")
    sort_by = c3.selectbox("Sort by", ["score_proxy", "popularity", "margin", "price"], index=1, key="cat_sort_v4")
    asc = c4.toggle("Ascending", value=False, key="cat_asc_v4")

    df["score_proxy"] = (0.55 * df["popularity"] + 0.45 * df["margin"]).round(3)

    if q.strip():
        df = df[df["name"].str.contains(q.strip(), case=False, na=False)]
    if cat != "All":
        df = df[df["category"] == cat]

    df = df.sort_values(sort_by, ascending=asc).reset_index(drop=True)
    safe_table(df, height=420)

# =============================================================================
# PAGE: Feedback Loop (NEW)
# =============================================================================
elif page == "🗣️ Feedback Loop (NEW)":
    st.markdown("### 🗣️ Feedback Loop (NEW)")
    st.caption("Stores likes/dislikes from the Live page (local session). Useful to explain online learning / bandits.")

    if not st.session_state.feedback:
        st.info("No feedback yet. Go to **Live Recommender** and click 👍/👎.")
    else:
        fb = pd.DataFrame(st.session_state.feedback)[:50]
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Recent signals")
            safe_table(fb, height=360)
        with c2:
            st.markdown("#### Aggregation")
            agg = fb.groupby(["item", "signal"]).size().reset_index(name="count")
            fig = go.Figure()
            for sig in ["like", "dislike"]:
                d = agg[agg["signal"] == sig]
                fig.add_trace(go.Bar(name=sig, x=d["item"], y=d["count"]))
            fig.update_layout(
                barmode="group",
                height=360,
                xaxis=dict(title="Item", gridcolor=T["grid"]),
                yaxis=dict(title="Count", gridcolor=T["grid"]),
                paper_bgcolor=T["plot_bg"], plot_bgcolor=T["plot_bg"],
                font=dict(color=T["text"]),
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: Run History
# =============================================================================
elif page == "🕒 Run History":
    st.markdown("### 🕒 Run History")
    st.caption("Last 8 runs (local session).")

    if not st.session_state.rec_history:
        st.info("No runs yet. Use **Live Recommender** first.")
    else:
        hist = pd.DataFrame(st.session_state.rec_history)
        safe_table(hist, height=420)