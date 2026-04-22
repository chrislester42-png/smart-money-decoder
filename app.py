import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
import time

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Money vs. Dumb Money Decoder",
    page_icon="SM",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — taste-skill design system
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Font: Outfit (approved by taste-skill, no Inter) */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global — off-black base (never pure #000) */
    .stApp {
        background-color: #111113;
        font-family: 'Outfit', sans-serif;
    }
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Sidebar refinement */
    section[data-testid="stSidebar"] {
        background-color: #18181b;
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        font-weight: 700;
        letter-spacing: -0.03em;
    }

    /* Metric cards — subtle elevation, single border, no gradient */
    .metric-card {
        background: #18181b;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 24px 20px;
        text-align: center;
        transition: border-color 0.25s ease;
    }
    .metric-card:hover {
        border-color: rgba(255,255,255,0.14);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 6px 0;
        letter-spacing: -0.03em;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #71717a;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 500;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #52525b;
        margin-top: 2px;
    }

    /* Signal badges — desaturated, inner-border style */
    .signal-badge {
        display: inline-block;
        padding: 8px 20px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        font-family: 'JetBrains Mono', monospace;
    }
    .signal-bullish {
        background: rgba(74, 222, 128, 0.08);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.2);
    }
    .signal-bearish {
        background: rgba(248, 113, 113, 0.08);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.2);
    }
    .signal-neutral {
        background: rgba(250, 204, 21, 0.08);
        color: #facc15;
        border: 1px solid rgba(250, 204, 21, 0.2);
    }

    /* Explanation boxes — subtle left accent, no heavy background */
    .explanation-box {
        background: rgba(255,255,255,0.02);
        border-left: 2px solid #3b82f6;
        padding: 18px 24px;
        border-radius: 0 10px 10px 0;
        margin: 16px 0;
        font-size: 0.9rem;
        line-height: 1.7;
        color: #a1a1aa;
    }
    .explanation-box strong {
        color: #e4e4e7;
    }
    .explanation-box em {
        color: #d4d4d8;
    }

    /* Tab styling — clean, minimal */
    div[data-testid="stTabs"] button {
        font-size: 0.92rem;
        font-weight: 500;
        font-family: 'Outfit', sans-serif;
        letter-spacing: 0.01em;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        font-weight: 600;
    }

    /* Headers — tighter tracking */
    .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Outfit', sans-serif;
        letter-spacing: -0.03em;
        font-weight: 700;
    }
    .stApp h1 { font-size: 2rem; }
    .stApp h2 { font-size: 1.6rem; }
    .stApp h3 { font-size: 1.15rem; color: #d4d4d8; }
    .stApp h4 {
        font-family: 'Outfit', sans-serif;
        font-size: 1.05rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #e4e4e7;
    }

    /* Data tables */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Dividers */
    hr {
        border-color: rgba(255,255,255,0.06);
    }

    /* Remove default streamlit padding bloat */
    .block-container {
        padding-top: 2rem;
    }

    /* Verdict boxes — the "bottom line" for each section */
    .verdict-box {
        border-radius: 12px;
        padding: 20px 24px;
        margin: 20px 0;
        font-size: 1.05rem;
        line-height: 1.6;
        font-weight: 500;
    }
    .verdict-box .verdict-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
        margin-bottom: 6px;
        font-family: 'JetBrains Mono', monospace;
    }
    .verdict-bullish {
        background: rgba(74, 222, 128, 0.06);
        border: 1px solid rgba(74, 222, 128, 0.15);
        color: #d4d4d8;
    }
    .verdict-bullish .verdict-label { color: #4ade80; }
    .verdict-bearish {
        background: rgba(248, 113, 113, 0.06);
        border: 1px solid rgba(248, 113, 113, 0.15);
        color: #d4d4d8;
    }
    .verdict-bearish .verdict-label { color: #f87171; }
    .verdict-neutral {
        background: rgba(250, 204, 21, 0.06);
        border: 1px solid rgba(250, 204, 21, 0.12);
        color: #d4d4d8;
    }
    .verdict-neutral .verdict-label { color: #facc15; }
    .verdict-info {
        background: rgba(59, 130, 246, 0.06);
        border: 1px solid rgba(59, 130, 246, 0.12);
        color: #d4d4d8;
    }
    .verdict-info .verdict-label { color: #3b82f6; }

    /* Intro hero section */
    .app-intro {
        padding: 12px 0 24px 0;
        max-width: 800px;
    }
    .app-intro p {
        color: #a1a1aa;
        font-size: 1.05rem;
        line-height: 1.7;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Black-Scholes IV Engine
# ─────────────────────────────────────────────
def bs_price(S, K, T, r, sigma, option_type="call"):
    """Black-Scholes option price."""
    if T <= 0 or sigma <= 0:
        return max(0, S - K) if option_type == "call" else max(0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility(price, S, K, T, r, option_type="call"):
    """Solve for implied volatility using Brent's method."""
    if T <= 0:
        return np.nan
    intrinsic = max(0, S - K) if option_type == "call" else max(0, K - S)
    if price <= intrinsic + 0.01:
        return np.nan
    try:
        iv = brentq(
            lambda sigma: bs_price(S, K, T, r, sigma, option_type) - price,
            0.001, 5.0, xtol=1e-6, maxiter=100
        )
        return iv if 0.01 < iv < 5.0 else np.nan
    except (ValueError, RuntimeError):
        return np.nan


def compute_chain_iv(chain_df, spot, T, r, option_type):
    """Compute IV for an entire options chain DataFrame."""
    ivs = []
    for _, row in chain_df.iterrows():
        mid = (row["bid"] + row["ask"]) / 2 if row["bid"] > 0 and row["ask"] > 0 else row["lastPrice"]
        if mid <= 0 or row["strike"] <= 0:
            ivs.append(np.nan)
            continue
        iv = implied_volatility(mid, spot, row["strike"], T, r, option_type)
        ivs.append(iv)
    return ivs


# ─────────────────────────────────────────────
# Retail vs. Institutional Scoring
# ─────────────────────────────────────────────
def score_contract(row, spot, median_oi, option_type, dte):
    """Score a contract from -1 (institutional) to +1 (retail).

    Retail fingerprints: OTM, short DTE, small OI, round strikes, high vol/OI.
    Institutional fingerprints: ATM/ITM, longer DTE, large OI, non-round strikes.
    """
    score = 0.0
    K = row["strike"]

    # Moneyness: OTM = retail, ITM = institutional
    if option_type == "call":
        moneyness = (K - spot) / spot
    else:
        moneyness = (spot - K) / spot
    if moneyness > 0.05:
        score += 0.25  # OTM — retail
    elif moneyness < -0.02:
        score -= 0.25  # ITM — institutional

    # DTE: short = retail, long = institutional
    if dte <= 7:
        score += 0.25
    elif dte <= 14:
        score += 0.10
    elif dte >= 60:
        score -= 0.25

    # Open interest: small = retail, large = institutional
    oi = row.get("openInterest", 0) or 0
    if median_oi > 0:
        if oi < median_oi * 0.3:
            score += 0.20
        elif oi > median_oi * 3:
            score -= 0.20

    # Round strikes: retail loves $5 and $10 increments
    if K % 10 == 0:
        score += 0.10
    elif K % 5 == 0:
        score += 0.05

    # Volume/OI ratio: high = new speculative positions (retail)
    vol = row.get("volume", 0) or 0
    if oi > 0 and vol / oi > 2:
        score += 0.20
    elif oi > 0 and vol / oi < 0.1:
        score -= 0.10

    return np.clip(score, -1, 1)


# ─────────────────────────────────────────────
# Data Fetching (cached)
# ─────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def fetch_ticker_data(ticker_symbol):
    """Fetch stock info and options expirations."""
    tk = yf.Ticker(ticker_symbol)
    spot = None
    name = ticker_symbol
    # Try fast_info first (lightweight, less likely to be rate limited)
    try:
        fi = tk.fast_info
        spot = fi.get("lastPrice") or fi.get("previousClose")
    except Exception:
        pass
    # Fallback to full info
    if spot is None:
        try:
            info = tk.info
            spot = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
            name = info.get("shortName", ticker_symbol)
        except Exception:
            pass
    # Last resort: use recent history
    if spot is None:
        try:
            hist = tk.history(period="5d")
            if len(hist) > 0:
                spot = hist["Close"].iloc[-1]
        except Exception:
            pass
    expirations = ()
    for attempt in range(3):
        try:
            expirations = tk.options
            break
        except Exception:
            if attempt < 2:
                time.sleep(2)
    return {"spot": spot, "name": name, "expirations": expirations}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_options_chain(ticker_symbol, expiration):
    """Fetch options chain for a given expiration."""
    tk = yf.Ticker(ticker_symbol)
    for attempt in range(3):
        try:
            chain = tk.option_chain(expiration)
            return chain.calls, chain.puts
        except Exception:
            if attempt < 2:
                time.sleep(2)
    return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(ticker_symbol, period="1y"):
    """Fetch historical price data."""
    tk = yf.Ticker(ticker_symbol)
    hist = tk.history(period=period)
    return hist


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_vix_history(period="2y"):
    """Fetch VIX historical data."""
    vix = yf.Ticker("^VIX")
    return vix.history(period=period)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Smart Money vs. Dumb Money")
    st.markdown(
        "<span style='color:#71717a; font-size:0.85rem; letter-spacing:2px; text-transform:uppercase;'>Decoder</span>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    ticker = st.text_input("Ticker Symbol", value="AAPL", max_chars=10).upper().strip()

    ticker_data = fetch_ticker_data(ticker)
    spot = ticker_data["spot"]
    expirations = ticker_data["expirations"]

    if spot is None or len(expirations) == 0:
        st.error(f"Could not load data for **{ticker}**. This can happen if Yahoo Finance is rate-limiting requests. Wait a moment and refresh, or try a different ticker.")
        st.stop()


    st.markdown(f"**{ticker_data['name']}** — ${spot:,.2f}")
    st.markdown("---")

    selected_exps = st.multiselect(
        "Expirations to Analyze",
        options=list(expirations),
        default=list(expirations[:4]),
        help="Select which expiration dates to include in the analysis."
    )
    if not selected_exps:
        st.warning("Select at least one expiration.")
        st.stop()

    sensitivity = st.slider(
        "Signal Sensitivity",
        min_value=0.5, max_value=2.0, value=1.0, step=0.1,
        help="Higher = more signals triggered (more sensitive to smaller divergences)."
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem; color:#52525b; line-height:1.6;'>"
        "Data: Yahoo Finance (real-time)<br>"
        "Model: Black-Scholes IV + behavioral flow heuristics"
        "</div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Load & process all selected chains
# ─────────────────────────────────────────────
r = 0.05  # risk-free rate approximation
today = datetime.now()

all_calls = []
all_puts = []
surface_data = []  # for 3D vol surface

with st.spinner("Loading options data..."):
    for exp_str in selected_exps:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
        T = max((exp_date - today).days / 365.0, 1 / 365)
        dte = max((exp_date - today).days, 1)

        calls, puts = fetch_options_chain(ticker, exp_str)

        # Compute IV
        calls = calls.copy()
        puts = puts.copy()
        calls["iv_computed"] = compute_chain_iv(calls, spot, T, r, "call")
        puts["iv_computed"] = compute_chain_iv(puts, spot, T, r, "put")
        calls["expiration"] = exp_str
        puts["expiration"] = exp_str
        calls["dte"] = dte
        puts["dte"] = dte
        calls["T"] = T

        # Retail/institutional scoring
        call_median_oi = calls["openInterest"].median() if "openInterest" in calls.columns else 0
        put_median_oi = puts["openInterest"].median() if "openInterest" in puts.columns else 0

        calls["retail_score"] = calls.apply(
            lambda row: score_contract(row, spot, call_median_oi, "call", dte), axis=1
        )
        puts["retail_score"] = puts.apply(
            lambda row: score_contract(row, spot, put_median_oi, "put", dte), axis=1
        )

        all_calls.append(calls)
        all_puts.append(puts)

        # Surface data — filter valid IVs
        for _, row in calls.iterrows():
            if not np.isnan(row["iv_computed"]) and 0.01 < row["iv_computed"] < 3:
                surface_data.append({
                    "strike": row["strike"],
                    "dte": dte,
                    "iv": row["iv_computed"],
                    "type": "call",
                    "expiration": exp_str,
                })
        for _, row in puts.iterrows():
            if not np.isnan(row["iv_computed"]) and 0.01 < row["iv_computed"] < 3:
                surface_data.append({
                    "strike": row["strike"],
                    "dte": dte,
                    "iv": row["iv_computed"],
                    "type": "put",
                    "expiration": exp_str,
                })

    all_calls_df = pd.concat(all_calls, ignore_index=True)
    all_puts_df = pd.concat(all_puts, ignore_index=True)
    surface_df = pd.DataFrame(surface_data)


# ─────────────────────────────────────────────
# Intro
# ─────────────────────────────────────────────
st.markdown(
    "<div class='app-intro'>"
    "<p>This app reads the <strong>options market</strong> to figure out who is betting what "
    "on a stock — everyday retail traders vs. large institutional investors. "
    "When these two groups disagree, it often means one of them is wrong. "
    "Historically, the institutions tend to be right.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Volatility Surface",
    "Smart vs. Dumb Money",
    "Divergence Signal",
    "Signal Backtest",
    "What Should I Do?",
])


# ═══════════════════════════════════════════════
# TAB 1: Volatility Surface & Skew
# ═══════════════════════════════════════════════
with tab1:
    st.markdown("## How Expensive Is Fear Right Now?")
    st.markdown(
        "<div class='explanation-box'>"
        "Think of options like insurance policies on a stock. <strong>Puts</strong> are insurance against a crash. "
        "<strong>Calls</strong> are bets on a rally. By comparing how expensive each type is, we can measure "
        "how scared or excited the market is about this stock right now."
        "</div>",
        unsafe_allow_html=True,
    )

    if len(surface_df) > 0:
        # Compute the key numbers
        nearest_exp = selected_exps[0]
        skew_calls = all_calls_df[all_calls_df["expiration"] == nearest_exp].copy()
        skew_puts = all_puts_df[all_puts_df["expiration"] == nearest_exp].copy()
        skew_calls = skew_calls[skew_calls["iv_computed"].notna() & skew_calls["strike"].between(spot * 0.85, spot * 1.15)]
        skew_puts = skew_puts[skew_puts["iv_computed"].notna() & skew_puts["strike"].between(spot * 0.85, spot * 1.15)]

        atm_calls_v = skew_calls[(skew_calls["strike"] - spot).abs() < spot * 0.03]
        otm_puts_v = skew_puts[skew_puts["strike"] < spot * 0.95]
        otm_calls_v = skew_calls[skew_calls["strike"] > spot * 1.05]

        atm_iv = atm_calls_v["iv_computed"].mean() * 100 if len(atm_calls_v) > 0 else 0
        put_iv = otm_puts_v["iv_computed"].mean() * 100 if len(otm_puts_v) > 0 else 0
        call_iv = otm_calls_v["iv_computed"].mean() * 100 if len(otm_calls_v) > 0 else 0

        # ── Simple bar chart: cost of crash insurance vs rally bets vs normal ──
        st.markdown("#### Price of Options by Type")
        st.markdown("Higher bars = more expensive = more demand from traders. Think of it like supply and demand for insurance.")

        bar_labels = [
            f"Crash Insurance\n(Puts below ${spot*0.95:.0f})",
            f"Normal Options\n(Near ${spot:.0f})",
            f"Rally Bets\n(Calls above ${spot*1.05:.0f})",
        ]
        bar_values = [put_iv, atm_iv, call_iv]
        bar_colors = ["#f87171", "#3b82f6", "#4ade80"]

        fig_bars = go.Figure()
        fig_bars.add_trace(go.Bar(
            x=bar_labels, y=bar_values,
            marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in bar_values],
            textposition="outside",
            textfont=dict(color="#d4d4d8", size=14, family="JetBrains Mono"),
        ))
        fig_bars.update_layout(
            yaxis_title="Implied Volatility (%)",
            paper_bgcolor="#111113",
            plot_bgcolor="#111113",
            font=dict(color="#a1a1aa", family="Outfit"),
            height=380,
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            margin=dict(l=0, r=0, t=20, b=0),
            showlegend=False,
        )
        st.plotly_chart(fig_bars, use_container_width=True)

        # ── 3D Surface (collapsed, for the wow factor) ──
        with st.expander("Advanced View: 3D Volatility Surface (click to expand)"):
            st.markdown("This shows the same data across *all* strike prices and expirations at once. Taller peaks = more expensive options.")
            strike_range = surface_df["strike"].between(spot * 0.8, spot * 1.2)
            surf_filtered = surface_df[strike_range].copy()
            if len(surf_filtered) > 10:
                fig_surface = go.Figure(data=[go.Mesh3d(
                    x=surf_filtered["strike"],
                    y=surf_filtered["dte"],
                    z=surf_filtered["iv"] * 100,
                    intensity=surf_filtered["iv"] * 100,
                    colorscale=[[0, "#18181b"], [0.3, "#3b82f6"], [0.6, "#a3e635"], [1, "#f87171"]],
                    colorbar=dict(title="IV %", ticksuffix="%"),
                    opacity=0.85,
                    hovertemplate="Strike: $%{x:.0f}<br>DTE: %{y}d<br>IV: %{z:.1f}%<extra></extra>",
                )])
                fig_surface.update_layout(
                    scene=dict(
                        xaxis_title="Strike Price ($)", yaxis_title="Days to Expiry", zaxis_title="Implied Volatility (%)",
                        bgcolor="#111113",
                        xaxis=dict(backgroundcolor="#111113", gridcolor="rgba(255,255,255,0.04)"),
                        yaxis=dict(backgroundcolor="#111113", gridcolor="rgba(255,255,255,0.04)"),
                        zaxis=dict(backgroundcolor="#111113", gridcolor="rgba(255,255,255,0.04)"),
                    ),
                    paper_bgcolor="#111113", plot_bgcolor="#111113",
                    font=dict(color="#a1a1aa", family="Outfit"),
                    margin=dict(l=0, r=0, t=30, b=0), height=450,
                )
                st.plotly_chart(fig_surface, use_container_width=True)

        # ── Verdict ──
        if atm_iv > 0:
            skew_r = put_iv / atm_iv
            premium_pct = (skew_r - 1) * 100
            if skew_r > 1.15:
                verdict_class = "verdict-bearish"
                verdict_text = (
                    f"Crash insurance is <strong>{premium_pct:.0f}% more expensive</strong> than normal options. "
                    f"Traders are paying a big premium to protect against a drop in {ticker}. "
                    f"This is driven by <strong>loss aversion</strong> — a behavioral bias where people fear losses "
                    f"roughly 2x more than they enjoy equivalent gains."
                )
            elif skew_r > 1.0:
                verdict_class = "verdict-neutral"
                verdict_text = (
                    f"Crash insurance costs about <strong>{premium_pct:.0f}% more</strong> than normal options. "
                    f"This is typical — there is always some fear premium baked in, but nothing unusual right now."
                )
            else:
                verdict_class = "verdict-bullish"
                verdict_text = (
                    f"Crash insurance is <strong>unusually cheap</strong> right now. "
                    f"Traders are not worried about a downturn in {ticker} — this can signal complacency."
                )
            st.markdown(
                f"<div class='{verdict_class} verdict-box'>"
                f"<div class='verdict-label'>Bottom Line</div>"
                f"{verdict_text}</div>",
                unsafe_allow_html=True,
            )
    else:
        st.warning("No valid IV data could be computed. Try a different ticker or expirations.")


# ═══════════════════════════════════════════════
# TAB 2: Smart vs. Dumb Money
# ═══════════════════════════════════════════════
with tab2:
    st.markdown("## Who Is Betting on This Stock?")
    st.markdown(
        "<div class='explanation-box'>"
        "We classify every options contract as <strong>retail-like</strong> or <strong>institutional-like</strong> "
        "based on behavioral patterns. Retail traders tend to buy cheap, short-term, long-shot bets "
        "(driven by overconfidence). Institutions trade larger, longer-term, and closer to the current price. "
        "Below you can see how much of the market each group controls."
        "</div>",
        unsafe_allow_html=True,
    )

    combined = pd.concat([
        all_calls_df.assign(option_type="call"),
        all_puts_df.assign(option_type="put"),
    ], ignore_index=True)

    combined = combined[combined["iv_computed"].notna()].copy()

    if len(combined) > 0:
        # Summary metrics
        vol_weighted_retail = np.average(
            combined["retail_score"],
            weights=np.maximum(combined["volume"].fillna(0), 1)
        )
        call_retail = combined[combined["option_type"] == "call"]["retail_score"].mean()
        put_retail = combined[combined["option_type"] == "put"]["retail_score"].mean()

        retail_call_vol = combined[
            (combined["option_type"] == "call") & (combined["retail_score"] > 0.2)
        ]["volume"].sum()
        inst_put_vol = combined[
            (combined["option_type"] == "put") & (combined["retail_score"] < 0.1)
        ]["volume"].sum()

        # Overall market share
        total_vol = combined["volume"].sum()
        retail_vol = combined[combined["retail_score"] > 0.1]["volume"].sum()
        inst_vol = combined[combined["retail_score"] <= 0.1]["volume"].sum()
        retail_pct = retail_vol / total_vol * 100 if total_vol > 0 else 50
        inst_pct = 100 - retail_pct

        col1, col2 = st.columns(2)
        with col1:
            r_color = "#4ade80" if retail_pct > 55 else "#facc15"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>Retail Traders</div>"
                f"<div class='metric-value' style='color:{r_color}'>{retail_pct:.0f}%</div>"
                f"<div style='color:#71717a;font-size:0.85rem'>of total options volume</div></div>",
                unsafe_allow_html=True,
            )
        with col2:
            i_color = "#7c3aed" if inst_pct > 55 else "#facc15"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>Institutional Traders</div>"
                f"<div class='metric-value' style='color:{i_color}'>{inst_pct:.0f}%</div>"
                f"<div style='color:#71717a;font-size:0.85rem'>of total options volume</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### Volume Breakdown by Expiration")
        st.markdown("How much trading volume comes from retail-style vs. institutional-style contracts at each expiration date.")

        # Bar chart: retail vs institutional volume by expiration
        bar_data = []
        for exp in selected_exps:
            exp_subset = combined[combined["expiration"] == exp]
            r_vol = exp_subset[exp_subset["retail_score"] > 0.1]["volume"].sum()
            i_vol = exp_subset[exp_subset["retail_score"] <= 0.1]["volume"].sum()
            bar_data.append({"Expiration": exp, "Retail Volume": r_vol, "Institutional Volume": i_vol})

        bar_df = pd.DataFrame(bar_data)

        if len(bar_df) > 0:
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=bar_df["Expiration"], y=bar_df["Retail Volume"],
                name="Retail", marker_color="#4ade80", opacity=0.85,
            ))
            fig_bar.add_trace(go.Bar(
                x=bar_df["Expiration"], y=bar_df["Institutional Volume"],
                name="Institutional", marker_color="#7c3aed", opacity=0.85,
            ))
            fig_bar.update_layout(
                barmode="group",
                xaxis_title="Expiration Date",
                yaxis_title="Trading Volume",
                paper_bgcolor="#111113",
                plot_bgcolor="#111113",
                font=dict(color="#a1a1aa", family="Outfit"),
                height=400,
                xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=20, b=0),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Verdict box
        if vol_weighted_retail > 0.15:
            v_class = "verdict-bearish"
            v_text = (
                f"Retail traders are <strong>dominating</strong> the options activity on {ticker} right now. "
                f"Heavy retail participation — especially in speculative calls — has historically been a contrarian warning sign. "
                f"When the crowd piles in, the smart money often takes the other side."
            )
        elif vol_weighted_retail < -0.05:
            v_class = "verdict-bullish"
            v_text = (
                f"Institutional traders are <strong>controlling</strong> the flow on {ticker}. "
                f"This typically means more methodical, hedged positioning rather than speculative bets."
            )
        else:
            v_class = "verdict-neutral"
            v_text = (
                f"The options market for {ticker} shows a <strong>balanced mix</strong> of retail and institutional activity. "
                f"Neither side is overwhelmingly dominant right now."
            )
        st.markdown(
            f"<div class='{v_class} verdict-box'>"
            f"<div class='verdict-label'>Bottom Line</div>"
            f"{v_text}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("No contract data available for analysis.")


# ═══════════════════════════════════════════════
# TAB 3: Divergence Signal
# ═══════════════════════════════════════════════
with tab3:
    st.markdown("## Are the Two Crowds Disagreeing?")
    st.markdown(
        "<div class='explanation-box'>"
        "This is the key question: are retail traders and institutional investors making <strong>opposite bets</strong>? "
        "When everyday traders are excited but the big players are quietly buying insurance, "
        "that disagreement — called a <strong>divergence</strong> — is often a warning sign. "
        "The reverse (retail panicking while institutions buy) is often an opportunity."
        "</div>",
        unsafe_allow_html=True,
    )

    if len(combined) > 0:
        # --- Retail Sentiment Score ---
        # Weighted toward call side, volume-weighted
        call_data = combined[combined["option_type"] == "call"]
        put_data = combined[combined["option_type"] == "put"]

        # Retail bullishness: how much retail-like call buying vs put buying
        retail_calls = call_data[call_data["retail_score"] > 0.1]
        retail_puts = put_data[put_data["retail_score"] > 0.1]
        rc_vol = retail_calls["volume"].sum() if len(retail_calls) > 0 else 0
        rp_vol = retail_puts["volume"].sum() if len(retail_puts) > 0 else 0
        retail_sentiment = (rc_vol - rp_vol) / (rc_vol + rp_vol + 1)  # -1 to +1

        # --- Institutional Positioning Score ---
        inst_calls = call_data[call_data["retail_score"] < 0.1]
        inst_puts = put_data[put_data["retail_score"] < 0.1]
        ic_oi = inst_calls["openInterest"].sum() if len(inst_calls) > 0 else 0
        ip_oi = inst_puts["openInterest"].sum() if len(inst_puts) > 0 else 0
        inst_positioning = (ip_oi - ic_oi) / (ip_oi + ic_oi + 1)  # positive = hedging (bearish)

        # --- Divergence ---
        # Retail bullish + Inst bearish = strong bearish divergence
        # Retail bearish + Inst bullish = strong bullish divergence
        raw_divergence = retail_sentiment + inst_positioning  # range roughly -2 to +2
        divergence = raw_divergence * sensitivity
        divergence_pct = min(abs(divergence) / 1.5 * 100, 100)

        if divergence > 0.3:
            signal = "BEARISH DIVERGENCE"
            signal_class = "signal-bearish"
            signal_desc = "Retail traders are betting on a rally, but institutions are buying protection. These two groups are making opposite bets — and historically, the institutions tend to be right."
        elif divergence < -0.3:
            signal = "BULLISH DIVERGENCE"
            signal_class = "signal-bullish"
            signal_desc = "Retail traders are nervous, but institutions are quietly accumulating positions. When smart money buys what the crowd is selling, it has historically been a buying opportunity."
        else:
            signal = "NO SIGNIFICANT DIVERGENCE"
            signal_class = "signal-neutral"
            signal_desc = "Both retail and institutional traders are roughly on the same page right now. No strong contrarian signal in either direction."

        # Display
        st.markdown(f"### <span class='{signal_class} signal-badge'>{signal}</span>", unsafe_allow_html=True)
        st.markdown(f"*{signal_desc}*")

        col1, col2, col3 = st.columns(3)
        with col1:
            rs_color = "#4ade80" if retail_sentiment > 0.1 else "#f87171" if retail_sentiment < -0.1 else "#facc15"
            rs_word = "Bullish" if retail_sentiment > 0.1 else "Bearish" if retail_sentiment < -0.1 else "Neutral"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>What Retail Thinks</div>"
                f"<div class='metric-value' style='color:{rs_color}'>{rs_word}</div>"
                f"<div style='color:#71717a;font-size:0.85rem'>Score: {retail_sentiment:+.2f}</div></div>",
                unsafe_allow_html=True,
            )
        with col2:
            ip_color = "#f87171" if inst_positioning > 0.1 else "#4ade80" if inst_positioning < -0.1 else "#facc15"
            ip_word = "Buying protection" if inst_positioning > 0.1 else "Buying in" if inst_positioning < -0.1 else "Neutral"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>What Institutions Are Doing</div>"
                f"<div class='metric-value' style='color:{ip_color}'>{ip_word}</div>"
                f"<div style='color:#71717a;font-size:0.85rem'>Score: {inst_positioning:+.2f}</div></div>",
                unsafe_allow_html=True,
            )
        with col3:
            div_color = "#f87171" if divergence > 0.3 else "#4ade80" if divergence < -0.3 else "#facc15"
            div_word = "Strong" if divergence_pct > 60 else "Moderate" if divergence_pct > 30 else "Weak"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>How Much They Disagree</div>"
                f"<div class='metric-value' style='color:{div_color}'>{divergence_pct:.0f}%</div>"
                f"<div style='color:#71717a;font-size:0.85rem'>{div_word} disagreement</div></div>",
                unsafe_allow_html=True,
            )

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=divergence,
            number=dict(suffix="", font=dict(size=36)),
            gauge=dict(
                axis=dict(range=[-1.5, 1.5], tickcolor="#666"),
                bar=dict(color=div_color, thickness=0.3),
                bgcolor="#18181b",
                borderwidth=0,
                steps=[
                    dict(range=[-1.5, -0.3], color="rgba(74,222,128,0.08)"),
                    dict(range=[-0.3, 0.3], color="rgba(250,204,21,0.06)"),
                    dict(range=[0.3, 1.5], color="rgba(248,113,113,0.08)"),
                ],
                threshold=dict(line=dict(color="white", width=2), thickness=0.8, value=divergence),
            ),
            title=dict(text="← Bullish Divergence | Bearish Divergence →", font=dict(size=14, color="#8b92a5")),
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#111113",
            font=dict(color="#a1a1aa", family="Outfit"),
            height=300,
            margin=dict(l=40, r=40, t=60, b=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Verdict box for divergence
        if divergence > 0.3:
            dv_class = "verdict-bearish"
            dv_text = (
                f"<strong>Caution warranted.</strong> Retail traders are betting heavily on {ticker} going up, "
                f"but institutional investors are quietly buying downside protection. When these two groups "
                f"make opposite bets, the institutions have historically been right more often. "
                f"This pattern — crowd euphoria vs. smart money hedging — has preceded pullbacks in the past."
            )
        elif divergence < -0.3:
            dv_class = "verdict-bullish"
            dv_text = (
                f"<strong>Potential opportunity.</strong> Retail traders are fearful about {ticker}, "
                f"but institutional investors appear to be accumulating positions. When smart money buys "
                f"what the crowd is panic-selling, it has historically been a favorable entry point."
            )
        else:
            dv_class = "verdict-neutral"
            dv_text = (
                f"<strong>No strong signal right now.</strong> Retail and institutional traders are roughly "
                f"aligned on {ticker}. The lack of divergence means there is no clear contrarian opportunity at this time."
            )
        st.markdown(
            f"<div class='{dv_class} verdict-box'>"
            f"<div class='verdict-label'>Bottom Line</div>"
            f"{dv_text}</div>",
            unsafe_allow_html=True,
        )

        # VIX context
        st.markdown("#### Current Volatility Regime")
        vix_hist = fetch_vix_history("2y")
        if len(vix_hist) > 0:
            current_vix = vix_hist["Close"].iloc[-1]
            vix_percentile = (vix_hist["Close"] < current_vix).mean() * 100

            vcol1, vcol2 = st.columns(2)
            with vcol1:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>VIX Level</div>"
                    f"<div class='metric-value' style='color:#3b82f6'>{current_vix:.1f}</div>"
                    f"<div style='color:#71717a;font-size:0.85rem'>{vix_percentile:.0f}th percentile (2yr)</div></div>",
                    unsafe_allow_html=True,
                )
            with vcol2:
                regime = "High Fear" if current_vix > 25 else "Elevated" if current_vix > 20 else "Complacent" if current_vix < 14 else "Normal"
                regime_color = "#f87171" if current_vix > 25 else "#facc15" if current_vix > 20 else "#4ade80" if current_vix < 14 else "#3b82f6"
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>Volatility Regime</div>"
                    f"<div class='metric-value' style='color:{regime_color}'>{regime}</div>"
                    f"<div style='color:#71717a;font-size:0.85rem'>Context for signal interpretation</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                "<div class='explanation-box'>"
                f"<strong>Interpretation:</strong> The VIX at {current_vix:.1f} ({vix_percentile:.0f}th percentile) means "
                f"{'the market is pricing in significant fear — divergence signals are more meaningful in this environment' if current_vix > 20 else 'the market is relatively calm — divergence signals may take longer to play out' if current_vix < 16 else 'the market is in a normal volatility regime — standard signal interpretation applies'}."
                "</div>",
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════
# TAB 4: Signal Backtest (Proxy)
# ═══════════════════════════════════════════════
with tab4:
    st.markdown("## What Happened in Similar Markets?")
    st.markdown(
        "<div class='explanation-box'>"
        "We looked at the past 2 years and found every period where the <strong>market fear level</strong> (VIX) "
        "and <strong>stock momentum</strong> looked similar to right now. Then we measured what happened to the "
        "stock over the next 5, 10, and 20 trading days. This tells us: when the market felt like this before, "
        "did the stock tend to go up or down?"
        "</div>",
        unsafe_allow_html=True,
    )

    price_hist = fetch_price_history(ticker, "2y")
    vix_hist = fetch_vix_history("2y")

    if len(price_hist) > 60 and len(vix_hist) > 60:
        # Align dates
        price_hist.index = price_hist.index.tz_localize(None)
        vix_hist.index = vix_hist.index.tz_localize(None)
        merged = price_hist[["Close"]].join(vix_hist[["Close"]].rename(columns={"Close": "VIX"}), how="inner")

        if len(merged) > 60:
            # Current conditions
            merged["returns_20d"] = merged["Close"].pct_change(20)
            merged["vix_pctile"] = merged["VIX"].rolling(252, min_periods=60).apply(
                lambda x: (x < x.iloc[-1]).mean() * 100, raw=False
            )
            merged["momentum"] = merged["Close"].pct_change(20)

            current_vix_pctile = merged["vix_pctile"].iloc[-1] if not np.isnan(merged["vix_pctile"].iloc[-1]) else 50
            current_momentum = merged["momentum"].iloc[-1] if not np.isnan(merged["momentum"].iloc[-1]) else 0

            # Find similar regimes: VIX percentile within 15 pts AND momentum within 5%
            merged["similar_regime"] = (
                (merged["vix_pctile"] - current_vix_pctile).abs() < 15
            ) & (
                (merged["momentum"] - current_momentum).abs() < 0.05
            )

            # Forward returns
            for days in [5, 10, 20]:
                merged[f"fwd_{days}d"] = merged["Close"].shift(-days) / merged["Close"] - 1

            similar = merged[merged["similar_regime"] & merged["fwd_5d"].notna()].copy()

            st.markdown(f"#### Today's Market Conditions")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                fear_word = "Very scared" if current_vix_pctile > 75 else "Somewhat nervous" if current_vix_pctile > 50 else "Relatively calm" if current_vix_pctile > 25 else "Very calm"
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>Market Fear Level</div>"
                    f"<div class='metric-value' style='color:#3b82f6'>{fear_word}</div>"
                    f"<div style='color:#71717a;font-size:0.85rem'>{current_vix_pctile:.0f}th percentile</div></div>",
                    unsafe_allow_html=True,
                )
            with rc2:
                mom_color = "#4ade80" if current_momentum > 0 else "#f87171"
                mom_word = "Rising" if current_momentum > 0.03 else "Slightly up" if current_momentum > 0 else "Slightly down" if current_momentum > -0.03 else "Falling"
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>Stock Trend (20 days)</div>"
                    f"<div class='metric-value' style='color:{mom_color}'>{mom_word}</div>"
                    f"<div style='color:#71717a;font-size:0.85rem'>{current_momentum*100:+.1f}%</div></div>",
                    unsafe_allow_html=True,
                )
            with rc3:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-label'>Similar Periods Found</div>"
                    f"<div class='metric-value' style='color:#facc15'>{len(similar)}</div>"
                    f"<div style='color:#71717a;font-size:0.85rem'>in the past 2 years</div></div>",
                    unsafe_allow_html=True,
                )

            if len(similar) >= 5:
                st.markdown("#### When the Market Felt Like This Before...")
                st.markdown(f"We found **{len(similar)} times** in the past 2 years where conditions were similar. Here is what happened to {ticker}:")

                # Simple metric cards for each horizon
                fwd_5 = similar["fwd_5d"].dropna()
                fwd_10 = similar["fwd_10d"].dropna()
                fwd_20 = similar["fwd_20d"].dropna()

                hc1, hc2, hc3 = st.columns(3)
                for col_obj, fwd, label in [(hc1, fwd_5, "After 1 Week"), (hc2, fwd_10, "After 2 Weeks"), (hc3, fwd_20, "After 1 Month")]:
                    avg_ret = fwd.mean() * 100
                    win_rate = (fwd > 0).mean() * 100
                    ret_color = "#4ade80" if avg_ret > 0.5 else "#f87171" if avg_ret < -0.5 else "#facc15"
                    with col_obj:
                        st.markdown(
                            f"<div class='metric-card'>"
                            f"<div class='metric-label'>{label}</div>"
                            f"<div class='metric-value' style='color:{ret_color}'>{avg_ret:+.1f}%</div>"
                            f"<div style='color:#71717a;font-size:0.85rem'>Went up {win_rate:.0f}% of the time</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                # Simple bar chart: avg return by horizon
                fig_fwd = go.Figure()
                horizons = ["1 Week", "2 Weeks", "1 Month"]
                avgs = [fwd_5.mean()*100, fwd_10.mean()*100, fwd_20.mean()*100]
                bar_colors_fwd = ["#4ade80" if v > 0 else "#f87171" for v in avgs]
                fig_fwd.add_trace(go.Bar(
                    x=horizons, y=avgs,
                    marker_color=bar_colors_fwd,
                    text=[f"{v:+.1f}%" for v in avgs],
                    textposition="outside",
                    textfont=dict(color="#d4d4d8", size=14, family="JetBrains Mono"),
                ))
                fig_fwd.add_hline(y=0, line_dash="dash", line_color="#52525b")
                fig_fwd.update_layout(
                    yaxis_title="Average Return (%)",
                    paper_bgcolor="#111113", plot_bgcolor="#111113",
                    font=dict(color="#a1a1aa", family="Outfit"),
                    height=320,
                    xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                    margin=dict(l=0, r=0, t=20, b=0),
                    showlegend=False,
                )
                st.plotly_chart(fig_fwd, use_container_width=True)

                # Detailed table in expander
                bh_returns = merged["fwd_20d"].dropna()
                sig_returns = similar["fwd_20d"].dropna()
                edge = sig_returns.mean() - bh_returns.mean()

                with st.expander("Advanced: Detailed statistics & comparison to buy-and-hold"):
                    results = []
                    for days, fwd in [(5, fwd_5), (10, fwd_10), (20, fwd_20)]:
                        results.append({
                            "Horizon": f"{days}-Day",
                            "Avg Return": f"{fwd.mean()*100:+.2f}%",
                            "Median Return": f"{fwd.median()*100:+.2f}%",
                            "Win Rate": f"{(fwd > 0).mean()*100:.0f}%",
                            "Worst": f"{fwd.min()*100:+.2f}%",
                            "Best": f"{fwd.max()*100:+.2f}%",
                            "Sharpe (ann.)": f"{fwd.mean() / fwd.std() * np.sqrt(252/days):.2f}" if fwd.std() > 0 else "N/A",
                        })
                    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

                    st.markdown(
                        f"**Buy & hold comparison:** In any random 20-day period, {ticker} averaged "
                        f"**{bh_returns.mean()*100:+.2f}%**. In periods similar to now, it averaged "
                        f"**{sig_returns.mean()*100:+.2f}%** — an edge of **{edge*100:+.2f}%**."
                    )

                # Verdict
                if sig_returns.mean() > bh_returns.mean() + 0.005:
                    bt_class = "verdict-bullish"
                    bt_text = (
                        f"<strong>History leans positive.</strong> In the {len(similar)} similar periods we found, "
                        f"{ticker} averaged <strong>{sig_returns.mean()*100:+.1f}%</strong> over 20 days and "
                        f"went up <strong>{(sig_returns>0).mean()*100:.0f}%</strong> of the time."
                    )
                elif sig_returns.mean() < bh_returns.mean() - 0.005:
                    bt_class = "verdict-bearish"
                    bt_text = (
                        f"<strong>History leans negative.</strong> In similar conditions, "
                        f"{ticker} averaged <strong>{sig_returns.mean()*100:+.1f}%</strong> over 20 days and "
                        f"only went up <strong>{(sig_returns>0).mean()*100:.0f}%</strong> of the time."
                    )
                else:
                    bt_class = "verdict-neutral"
                    bt_text = (
                        f"<strong>History is inconclusive.</strong> In similar conditions, {ticker}'s performance was "
                        f"roughly in line with any other period — no clear lean in either direction."
                    )
                st.markdown(
                    f"<div class='{bt_class} verdict-box'>"
                    f"<div class='verdict-label'>Bottom Line</div>"
                    f"{bt_text}</div>",
                    unsafe_allow_html=True,
                )

            else:
                st.warning(f"Only {len(similar)} similar periods found — need at least 5 for meaningful analysis. Try adjusting the ticker or wait for more market data.")

            # Methodology note
            st.markdown("---")
            st.markdown(
                "<div class='explanation-box'>"
                "<strong>A note on methodology:</strong> This is not a direct backtest of our divergence signal — "
                "free historical options data does not exist. Instead, we found past periods where the market fear level "
                "and stock momentum were similar to today and measured what happened next. A more rigorous version "
                "would use historical options chain data from WRDS OptionMetrics or FactSet. "
                "These results are for educational purposes and should not be used as investment advice."
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.warning("Insufficient price or VIX history for backtest analysis.")


# ═══════════════════════════════════════════════
# TAB 5: What Should I Do?
# ═══════════════════════════════════════════════
with tab5:
    st.markdown("## Putting It All Together")
    st.markdown(
        "<div class='explanation-box'>"
        "This tab combines all four analyses into a single, actionable summary. "
        "Instead of reading each chart separately, here is what the data is telling you — "
        "and what a disciplined investor might consider doing with this information."
        "</div>",
        unsafe_allow_html=True,
    )

    if len(combined) > 0:
        # Recompute key signals (some may already exist from tab3 scope)
        call_data_t5 = combined[combined["option_type"] == "call"]
        put_data_t5 = combined[combined["option_type"] == "put"]

        retail_calls_t5 = call_data_t5[call_data_t5["retail_score"] > 0.1]
        retail_puts_t5 = put_data_t5[put_data_t5["retail_score"] > 0.1]
        rc_vol_t5 = retail_calls_t5["volume"].sum() if len(retail_calls_t5) > 0 else 0
        rp_vol_t5 = retail_puts_t5["volume"].sum() if len(retail_puts_t5) > 0 else 0
        retail_sent_t5 = (rc_vol_t5 - rp_vol_t5) / (rc_vol_t5 + rp_vol_t5 + 1)

        inst_calls_t5 = call_data_t5[call_data_t5["retail_score"] < 0.1]
        inst_puts_t5 = put_data_t5[put_data_t5["retail_score"] < 0.1]
        ic_oi_t5 = inst_calls_t5["openInterest"].sum() if len(inst_calls_t5) > 0 else 0
        ip_oi_t5 = inst_puts_t5["openInterest"].sum() if len(inst_puts_t5) > 0 else 0
        inst_pos_t5 = (ip_oi_t5 - ic_oi_t5) / (ip_oi_t5 + ic_oi_t5 + 1)

        raw_div_t5 = retail_sent_t5 + inst_pos_t5
        div_t5 = raw_div_t5 * sensitivity

        vol_weighted_t5 = np.average(
            combined["retail_score"],
            weights=np.maximum(combined["volume"].fillna(0), 1)
        )

        # Skew ratio
        skew_r_t5 = 1.0
        atm_c = all_calls_df[
            (all_calls_df["expiration"] == selected_exps[0]) &
            ((all_calls_df["strike"] - spot).abs() < spot * 0.03) &
            all_calls_df["iv_computed"].notna()
        ]
        otm_p = all_puts_df[
            (all_puts_df["expiration"] == selected_exps[0]) &
            (all_puts_df["strike"] < spot * 0.95) &
            all_puts_df["iv_computed"].notna()
        ]
        if len(atm_c) > 0 and len(otm_p) > 0:
            a_iv = atm_c["iv_computed"].mean()
            p_iv = otm_p["iv_computed"].mean()
            if a_iv > 0:
                skew_r_t5 = p_iv / a_iv

        # VIX context
        vix_hist_t5 = fetch_vix_history("2y")
        current_vix_t5 = vix_hist_t5["Close"].iloc[-1] if len(vix_hist_t5) > 0 else 20
        vix_pct_t5 = (vix_hist_t5["Close"] < current_vix_t5).mean() * 100 if len(vix_hist_t5) > 0 else 50

        # ── Build the composite signal ──
        # Score each dimension from -1 (bearish) to +1 (bullish)
        scores = {}

        # Divergence signal (most important)
        if div_t5 > 0.3:
            scores["Divergence"] = -1  # bearish divergence
        elif div_t5 < -0.3:
            scores["Divergence"] = 1  # bullish divergence
        else:
            scores["Divergence"] = 0

        # Flow tilt
        if vol_weighted_t5 > 0.15:
            scores["Flow"] = -0.5  # heavy retail = contrarian bearish
        elif vol_weighted_t5 < -0.05:
            scores["Flow"] = 0.5
        else:
            scores["Flow"] = 0

        # Fear level (skew)
        if skew_r_t5 > 1.15:
            scores["Fear"] = 0.3  # high fear often = contrarian bullish
        elif skew_r_t5 < 0.95:
            scores["Fear"] = -0.3  # complacency = contrarian bearish
        else:
            scores["Fear"] = 0

        # VIX regime
        if current_vix_t5 > 25:
            scores["VIX"] = 0.3  # extreme fear = contrarian bullish
        elif current_vix_t5 < 14:
            scores["VIX"] = -0.3  # extreme complacency = contrarian bearish
        else:
            scores["VIX"] = 0

        composite = sum(scores.values())

        # ── Display ──
        st.markdown("#### Signal Summary")

        # Signal table
        signal_rows = []
        labels = {
            "Divergence": "Retail vs. Institutional disagreement",
            "Flow": "Who is dominating the options market",
            "Fear": "How expensive is crash protection",
            "VIX": "Overall market fear level",
        }
        for key, val in scores.items():
            if val > 0.2:
                reading = "Bullish"
                color = "#4ade80"
            elif val < -0.2:
                reading = "Bearish"
                color = "#f87171"
            else:
                reading = "Neutral"
                color = "#facc15"
            signal_rows.append({"Factor": labels[key], "Reading": reading, "color": color, "score": val})

        for row in signal_rows:
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; align-items:center; "
                f"padding:14px 20px; border-bottom:1px solid rgba(255,255,255,0.05);'>"
                f"<span style='color:#d4d4d8; font-size:0.95rem;'>{row['Factor']}</span>"
                f"<span style='color:{row['color']}; font-weight:600; font-family:JetBrains Mono,monospace; "
                f"font-size:0.9rem;'>{row['Reading']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

        # Overall composite verdict
        if composite > 0.5:
            overall_class = "verdict-bullish"
            overall_signal = "LEANING BULLISH"
            overall_text = (
                f"The options market for <strong>{ticker}</strong> is showing more bullish than bearish signals. "
                f"Institutional investors appear to be positioned for upside, and/or retail fear is creating "
                f"a contrarian buying opportunity."
            )
            action_items = [
                f"A long-term investor might view current prices as attractive for building a position in {ticker}.",
                "The elevated fear in options pricing means downside protection is expensive — selling puts (if experienced) could capture that premium.",
                "Consider dollar-cost averaging rather than going all-in, since no signal is 100% reliable.",
            ]
        elif composite < -0.5:
            overall_class = "verdict-bearish"
            overall_signal = "LEANING BEARISH"
            overall_text = (
                f"The options market for <strong>{ticker}</strong> is flashing caution signals. "
                f"Retail traders are overly optimistic while institutional investors appear to be hedging, "
                f"and/or the market is showing signs of complacency."
            )
            action_items = [
                f"This is not necessarily a signal to sell {ticker}, but it suggests caution before adding new exposure.",
                "If you already own the stock, consider buying protective puts — downside insurance is relatively cheap when fear is low.",
                "Wait for the divergence to resolve before making large bets. The crowd is often wrong, but timing is difficult.",
            ]
        else:
            overall_class = "verdict-neutral"
            overall_signal = "NEUTRAL / WAIT AND SEE"
            overall_text = (
                f"The options market for <strong>{ticker}</strong> is not sending a clear signal in either direction. "
                f"Retail and institutional positioning is roughly aligned, and volatility conditions are moderate."
            )
            action_items = [
                f"There is no strong reason to rush into or out of {ticker} based on options flow right now.",
                "Keep monitoring — divergences can emerge quickly, especially around earnings or macro events.",
                "Focus on fundamentals (earnings, valuation, industry trends) since the options market isn't providing a clear edge.",
            ]

        # Big signal display
        st.markdown(
            f"<div class='{overall_class} verdict-box' style='text-align:center; padding:32px;'>"
            f"<div class='verdict-label' style='font-size:0.8rem;'>Overall Signal</div>"
            f"<div style='font-size:1.8rem; font-weight:700; font-family:JetBrains Mono,monospace; "
            f"margin:8px 0;'>{overall_signal}</div>"
            f"<div style='font-size:0.95rem; max-width:600px; margin:0 auto;'>{overall_text}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Actionable items
        st.markdown("#### What You Might Consider")
        for i, item in enumerate(action_items, 1):
            st.markdown(
                f"<div style='display:flex; gap:14px; padding:14px 0; "
                f"border-bottom:1px solid rgba(255,255,255,0.04);'>"
                f"<span style='color:#3b82f6; font-weight:700; font-family:JetBrains Mono,monospace; "
                f"font-size:1.1rem; min-width:24px;'>{i}</span>"
                f"<span style='color:#d4d4d8; font-size:0.95rem; line-height:1.6;'>{item}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Disclaimer
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='explanation-box'>"
            "<strong>Important:</strong> This tool is for educational and informational purposes only. "
            "It is not investment advice. Options flow analysis is one lens among many — it should be "
            "combined with fundamental analysis, risk management, and your own financial situation before "
            "making any investment decisions. Past patterns do not guarantee future results."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("No data available to generate recommendations.")
