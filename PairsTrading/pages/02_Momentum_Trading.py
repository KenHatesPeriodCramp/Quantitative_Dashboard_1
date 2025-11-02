# pages/02_Momentum_Trading.py
# Time-Series Momentum (Moskowitz–Ooi–Pedersen, 2012) — minimal aesthetic

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ===================== helpers =====================
@st.cache_data(ttl=3600)
def fetch_monthly_close(tickers):
    data = yf.download(tickers, period="max", interval="1mo",
                       auto_adjust=True, progress=False, threads=True)
    if data is None or len(data) == 0:
        return None
    close = data["Close"] if "Close" in data else data.xs("Close", axis=1, level=0, drop_level=True)
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.dropna(how="all")
    close.index = close.index.to_period("M").to_timestamp("M")  # month-end
    return close

def ewma_annualized_vol(ret, com_months=6.0):
    vol_m = ret.ewm(com=com_months, adjust=False).std()
    return vol_m * np.sqrt(12)

def _signals(signal):
    s = signal.fillna(0)
    prev = s.shift(1).fillna(0)
    entry = (prev == 0) & (s != 0)
    flip  = (prev != 0) & (s != 0) & (s != prev)
    exit_ = (prev != 0) & (s == 0)
    return entry, flip, exit_

def tsmom_single(price, k=12, target_vol=40.0, ewma_com=6.0, tc_bps=0.0):
    price = price.dropna()
    if len(price) < k + 18:
        return None
    ret = price.pct_change().dropna()
    cum_k = ret.rolling(k).sum()
    signal = np.sign(cum_k).astype(float)

    vol_ann = ewma_annualized_vol(ret, com_months=ewma_com).replace(0, np.nan)
    pos = (signal.shift(1) * ((target_vol/100.0) / vol_ann.shift(1))).fillna(0.0)

    turnover = pos.diff().abs().fillna(0.0)
    cost = turnover * (tc_bps / 10000.0)

    pnl_gross = pos * ret
    pnl = pnl_gross - cost
    equity = (1 + pnl).cumprod() - 1
    dd = equity / equity.cummax() - 1

    ann_ret = (1 + pnl.mean())**12 - 1
    ann_vol = pnl.std() * np.sqrt(12)
    sharpe = ann_ret/ann_vol if ann_vol > 0 else 0.0
    dvol = pnl[pnl < 0].std() * np.sqrt(12)
    sortino = ann_ret/dvol if dvol and dvol > 0 else 0.0
    calmar = ann_ret/(-dd.min()) if dd.min() < 0 else np.inf
    win_rate = float((pnl > 0).mean())

    entry, flip, exit_ = _signals(signal)

    audit = pd.DataFrame({
        "Price": price,
        "Ret_t": ret,
        f"CumRet_{k}m_t": cum_k,
        "Signal_t": signal,
        "Signal_(t-1)": signal.shift(1),
        "Vol_ann_(t-1)": vol_ann.shift(1),
        "Pos_t(×)": pos,
        "Turnover_t": turnover,
        "Cost_t": cost,
        "PnL_gross_t": pnl_gross,
        "PnL_net_t": pnl,
        "Equity": equity
    }).dropna()

    return dict(
        price=price, ret=ret, cum_k=cum_k, signal=signal, vol_ann=vol_ann, pos=pos,
        entry=entry, flip=flip, exit=exit_, pnl=pnl, pnl_gross=pnl_gross, cost=cost,
        equity=equity, dd=dd, audit=audit,
        ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe, sortino=sortino, calmar=calmar, win_rate=win_rate,
        current_price=price.iloc[-1],
        current_signal=int(signal.dropna().iloc[-1]) if not signal.dropna().empty else 0,
        current_pos=float(pos.dropna().iloc[-1]) if not pos.dropna().empty else 0.0
    )

def tsmom_portfolio(prices, k=12, target_vol=40.0, ewma_com=6.0, tc_bps=0.0):
    per, pnl_cols = {}, []
    for c in prices.columns:
        r = tsmom_single(prices[c], k, target_vol, ewma_com, tc_bps)
        if r:
            per[c] = r
            pnl_cols.append(r["pnl"].rename(c))
    if not pnl_cols:
        return None
    pnl = pd.concat(pnl_cols, axis=1).mean(axis=1)
    equity = (1 + pnl).cumprod() - 1
    dd = equity / equity.cummax() - 1
    ann_ret = (1 + pnl.mean())**12 - 1
    ann_vol = pnl.std() * np.sqrt(12)
    sharpe = ann_ret/ann_vol if ann_vol > 0 else 0.0
    return dict(pnl=pnl, equity=equity, dd=dd, ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe, per=per)

# ---------- minimal plot styling ----------
def _minimal_fig(fig, height=420, showlegend=False):
    fig.update_layout(
        template="simple_white",
        height=height,
        margin=dict(l=40, r=20, t=30, b=30),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
            itemclick=False, itemdoubleclick=False
        ),
        showlegend=showlegend
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(zeroline=False, gridcolor="rgba(0,0,0,0.06)")
    return fig

CARD_CSS = """
<style>
:root {
  --fg: #111827;
  --muted: #6b7280;
  --border: #e5e7eb;
  --bg: #ffffff;
}
* { font-family: ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji"; }
.h1 { font-size:2rem; font-weight:700; color:var(--fg); text-align:center; margin: 0.25rem 0 0.25rem; }
.h2 { font-size:0.95rem; color:var(--muted); text-align:center; margin-bottom:0.75rem; }
.small { color:var(--muted); font-size:0.9rem; }
.card {
  border:1px solid var(--border); border-radius:12px; padding:12px 14px; background:var(--bg);
}
.metric {
  display:flex; flex-direction:column; gap:2px; align-items:center; padding:10px 8px;
  border:1px solid var(--border); border-radius:10px;
}
.metric .label { color:var(--muted); font-size:0.8rem; }
.metric .value { color:var(--fg); font-weight:600; font-size:1.05rem; }
hr { border: none; border-top: 1px solid var(--border); margin: 0.75rem 0; }
</style>
"""

# ===================== entrypoint =====================
def main():
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    st.markdown('<div class="h1">Time-Series Momentum</div>', unsafe_allow_html=True)
    st.markdown('<div class="h2">Moskowitz–Ooi–Pedersen (2012)</div>', unsafe_allow_html=True)

    # ----- sidebar (compact) -----
    with st.sidebar:
        st.markdown("#### Controls")
        mode = st.radio("", ["Single Stock", "Portfolio"], horizontal=True, label_visibility="collapsed")
        k = st.slider("Look-back k (months)", 6, 18, 12, 1)
        target_vol = st.slider("Target Annual Vol (%)", 10, 80, 40, 5)
        ewma_com = st.slider("EWMA CoM (months)", 3.0, 12.0, 6.0, 0.5)
        tc_bps = st.slider("Tx Cost (bps per |Δpos|)", 0, 50, 5)
        st.markdown("<hr>", unsafe_allow_html=True)
        if mode == "Single Stock":
            ticker = st.text_input("Ticker (Yahoo)", "KBANK.BK").strip().upper()
            go_btn = st.button("Run", use_container_width=True)
        else:
            default = "AOT.BK, CPALL.BK, KBANK.BK, PTT.BK, SCB.BK"
            tickers = [t.strip().upper() for t in st.text_area("Tickers (comma-separated)", default, height=84).split(",") if t.strip()]
            go_btn = st.button("Run", use_container_width=True)

    with st.expander("Method (concise)", expanded=False):
        st.markdown(
            "Momentum $M_t=\\sum_{i=1}^{k} r_{t-i}$; signal $s_t=\\mathrm{sign}(M_t)\\in\\{-1,0,+1\\}$. "
            "**One-month lag** for trading: $\\text{pos}_t=s_{t-1}\\cdot \\text{targetVol}/\\sigma^{ann}_{t-1}$. "
            "PnL $=\\text{pos}_t\\cdot r_t - \\text{cost}\\cdot|\\Delta\\text{pos}_t|$.",
            help="Classic time-series momentum implementation with volatility scaling and simple transaction costs."
        )

    # ----- SINGLE -----
    if mode == "Single Stock":
        if not go_btn:
            st.caption("Pick parameters and press **Run**.")
            return

        px = fetch_monthly_close([ticker])
        if px is None or ticker not in px.columns:
            st.error("Could not load data for that ticker.")
            return
        R = tsmom_single(px[ticker], k=k, target_vol=target_vol, ewma_com=ewma_com, tc_bps=tc_bps)
        if not R:
            st.warning("Not enough data to run TSMOM.")
            return

        # minimal metrics row
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        for c, lab, val in [
            (c1,"CAGR", f"{R['ann_ret']:.1%}"),
            (c2,"Ann.Vol", f"{R['ann_vol']:.1%}"),
            (c3,"Sharpe", f"{R['ann_ret']/R['ann_vol'] if R['ann_vol']>0 else 0:.2f}"),
            (c4,"Sortino", f"{R['sortino']:.2f}"),
            (c5,"Calmar", f"{R['calmar']:.2f}"),
            (c6,"Win Rate", f"{R['win_rate']:.1%}"),
        ]:
            with c:
                st.markdown(f'<div class="metric"><div class="label">{lab}</div><div class="value">{val}</div></div>', unsafe_allow_html=True)

        # Price + trade points (subtle)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=R["price"].index, y=R["price"], name="Price", line=dict(width=1.8)))
        ent_idx = R["entry"][R["entry"]].index
        flp_idx = R["flip"][R["flip"]].index
        ex_idx  = R["exit"][R["exit"]].index
        if len(ent_idx) > 0:
            fig1.add_trace(go.Scatter(x=ent_idx, y=R["price"].reindex(ent_idx), mode="markers",
                                      name="Entry", marker=dict(symbol="triangle-up", size=10)))
        if len(flp_idx) > 0:
            fig1.add_trace(go.Scatter(x=flp_idx, y=R["price"].reindex(flp_idx), mode="markers",
                                      name="Flip", marker=dict(symbol="diamond", size=9)))
        if len(ex_idx) > 0:
            fig1.add_trace(go.Scatter(x=ex_idx, y=R["price"].reindex(ex_idx), mode="markers",
                                      name="Exit", marker=dict(symbol="x", size=9)))
        _minimal_fig(fig1, height=380, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

        # Signal & position
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                             row_heights=[0.44, 0.56])
        fig2.add_trace(go.Scatter(x=R["signal"].index, y=R["signal"], name="Signal",
                                  line=dict(width=1.8), line_shape="hv"), row=1, col=1)
        fig2.update_yaxes(range=[-1.2, 1.2], tickvals=[-1,0,1], row=1, col=1)
        fig2.add_trace(go.Scatter(x=R["pos"].index, y=R["pos"], name="Position (×)",
                                  line=dict(width=1.8)), row=2, col=1)
        _minimal_fig(fig2, height=460, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

        # Equity & drawdown
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                             row_heights=[0.6, 0.4])
        fig3.add_trace(go.Scatter(x=R["equity"].index, y=R["equity"], name="Equity",
                                  line=dict(width=1.8)), row=1, col=1)
        fig3.add_trace(go.Scatter(x=R["dd"].index, y=R["dd"], name="Drawdown",
                                  fill="tozeroy", line=dict(width=1.2)), row=2, col=1)
        fig3.update_yaxes(tickformat=".0%", row=2, col=1)
        _minimal_fig(fig3, height=480, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

        with st.expander("Calculation audit (last 24 rows)"):
            st.dataframe(R["audit"].tail(24), use_container_width=True)

    # ----- PORTFOLIO -----
    else:
        if not go_btn:
            st.caption("Paste tickers and press **Run**.")
            return

        prices = fetch_monthly_close(tickers)
        if prices is None or prices.dropna(how='all').empty:
            st.error("Could not load data for those tickers.")
            return

        P = tsmom_portfolio(prices, k=k, target_vol=target_vol, ewma_com=ewma_com, tc_bps=tc_bps)
        if not P:
            st.warning("Not enough overlapping data.")
            return

        c1,c2,c3 = st.columns(3)
        for c, lab, val in [
            (c1,"CAGR", f"{P['ann_ret']:.1%}"),
            (c2,"Ann.Vol", f"{P['ann_vol']:.1%}"),
            (c3,"Sharpe", f"{P['ann_ret']/P['ann_vol'] if P['ann_vol']>0 else 0:.2f}"),
        ]:
            with c:
                st.markdown(f'<div class="metric"><div class="label">{lab}</div><div class="value">{val}</div></div>', unsafe_allow_html=True)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            row_heights=[0.6, 0.4])
        fig.add_trace(go.Scatter(x=P["equity"].index, y=P["equity"], name="Equity", line=dict(width=1.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=P["dd"].index, y=P["dd"], name="Drawdown",
                                 fill="tozeroy", line=dict(width=1.2)), row=2, col=1)
        fig.update_yaxes(tickformat=".0%", row=2, col=1)
        _minimal_fig(fig, height=480, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Per-asset (expand)")
        for t, r in P["per"].items():
            with st.expander(t, expanded=False):
                fig1 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                     row_heights=[0.4, 0.22, 0.38])
                fig1.add_trace(go.Scatter(x=r["price"].index, y=r["price"], name="Price", line=dict(width=1.6)), row=1, col=1)
                ent = r["entry"][r["entry"]].index; flp = r["flip"][r["flip"]].index; ex = r["exit"][r["exit"]].index
                if len(ent)>0: fig1.add_trace(go.Scatter(x=ent, y=r["price"].reindex(ent), mode="markers",
                                                         name="Entry", marker=dict(symbol="triangle-up", size=9)), row=1, col=1)
                if len(flp)>0: fig1.add_trace(go.Scatter(x=flp, y=r["price"].reindex(flp), mode="markers",
                                                         name="Flip", marker=dict(symbol="diamond", size=9)), row=1, col=1)
                if len(ex)>0: fig1.add_trace(go.Scatter(x=ex, y=r["price"].reindex(ex), mode="markers",
                                                        name="Exit", marker=dict(symbol="x", size=9)), row=1, col=1)
                fig1.add_trace(go.Scatter(x=r["signal"].index, y=r["signal"], name="Signal",
                                          line_shape="hv", line=dict(width=1.4)), row=2, col=1)
                fig1.update_yaxes(range=[-1.2,1.2], tickvals=[-1,0,1], row=2, col=1)
                fig1.add_trace(go.Scatter(x=r["equity"].index, y=r["equity"], name="Equity", line=dict(width=1.6)), row=3, col=1)
                _minimal_fig(fig1, height=580, showlegend=False)
                st.plotly_chart(fig1, use_container_width=True)

# NOTE: Do not call st.set_page_config here (only in the main app).
# Run via Streamlit multipage app loader.
if __name__ == "__main__":
    main()
