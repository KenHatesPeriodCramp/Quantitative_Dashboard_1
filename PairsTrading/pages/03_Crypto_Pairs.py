# pages/03_Crypto_Pairs.py
"""
Crypto Pairs – Scanner + ECM + Half-life + Backtester
Timeframe-safe fetch (yfinance.history) • Diagnostics safe • Robust & readable
"""

from __future__ import annotations

import time
import warnings
from datetime import datetime, timedelta
from itertools import combinations
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")


# ============================== Utilities ==============================

def _safe_series(x, name: str | None = None) -> pd.Series:
    s = pd.Series(x).squeeze()
    s = pd.to_numeric(s, errors="coerce").astype(float).dropna()
    if name:
        s.name = name
    return s


def _align_xy(y: pd.Series, x: pd.Series) -> Tuple[pd.Series | None, pd.Series | None]:
    common = y.dropna().index.intersection(x.dropna().index)
    if len(common) == 0:
        return None, None
    return y.loc[common], x.loc[common]


def _pct_returns(price: pd.Series) -> pd.Series:
    s = _safe_series(price)
    return s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def _half_life(spread: pd.Series) -> float:
    """ OU half-life via Δs_t = c + φ s_{t-1} + ε_t  ⇒  HL = ln2 / -ln(1+φ) """
    s = _safe_series(spread)
    if len(s) < 40:
        return np.nan
    y = s.diff()            # Δs_t
    x = s.shift(1)          # s_{t-1}
    y, x = _align_xy(y, x)
    if y is None or len(y) < 30:
        return np.nan
    X = add_constant(x.values.reshape(-1, 1), has_constant="add")
    try:
        phi = float(OLS(y.values, X).fit().params[1])
        if 1.0 + phi <= 0.0:
            return np.nan
        return float(np.log(2.0) / -np.log(1.0 + phi))
    except Exception:
        return np.nan


def _ecm_on_window(alpha: float, beta: float, x: pd.Series, y: pd.Series, idx: pd.Index) -> dict:
    """ ECM: Δy_t = c + γ1 Δx_t + φ ε_{t-1} + u_t on the given index window. """
    eps = y - (alpha + beta * x)
    eps = pd.Series(eps.values, index=y.index)

    y_w, x_w, eps_w = y.loc[idx], x.loc[idx], eps.loc[idx]
    dy, dx = y_w.diff(), x_w.diff()
    e_lag = eps_w.shift(1)

    df = pd.concat([dy, dx, e_lag], axis=1, keys=["dy", "dx", "eps_lag"]).dropna()
    if len(df) < 30:
        return {"phi": np.nan, "phi_p": np.nan, "gamma1": np.nan, "gamma1_p": np.nan, "nobs": len(df)}

    X = add_constant(df[["dx", "eps_lag"]], has_constant="add")
    fit = OLS(df["dy"].values, X.values).fit()
    const, gamma1, phi = map(float, fit.params)
    p_c, p_g1, p_phi = map(float, fit.pvalues)
    return {"phi": phi, "phi_p": p_phi, "gamma1": gamma1, "gamma1_p": p_g1, "nobs": int(len(df))}


def _drawdown(equity: pd.Series) -> pd.Series:
    wealth = 1.0 + equity.fillna(0.0)
    peak = wealth.cummax()
    return wealth / peak - 1.0


# ============================== Data Layer =============================

def _extract_close_volume(df: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:
    """
    Handle DataFrame/Series/MultiIndex variations from yfinance.
    Returns (close, volume) or (None, None) if cannot resolve.
    """
    if df is None or len(df) == 0:
        return None, None

    # If it's a Series already
    if isinstance(df, pd.Series):
        close = pd.to_numeric(df, errors="coerce")
        return close, pd.Series(index=close.index, dtype=float)

    # If MultiIndex columns, try to select top-level 'Close'/'Adj Close'
    if isinstance(df.columns, pd.MultiIndex):
        cols = df.columns.get_level_values(0)
        if "Close" in cols:
            close = df.xs("Close", axis=1, level=0, drop_level=True)
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        elif "Adj Close" in cols:
            close = df.xs("Adj Close", axis=1, level=0, drop_level=True)
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            close = None
        volume = None
        if "Volume" in cols:
            volume = df.xs("Volume", axis=1, level=0, drop_level=True)
            if isinstance(volume, pd.DataFrame):
                volume = volume.iloc[:, 0]
        return close, volume

    # Regular columns
    close = None
    if "Close" in df.columns:
        close = df["Close"]
    elif "Adj Close" in df.columns:
        close = df["Adj Close"]
    volume = df["Volume"] if "Volume" in df.columns else None

    return close, volume


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_crypto_series(ticker: str, interval: str, lookback_days: int):
    """
    Robust single-ticker fetch using .history(period=...) which works for 1d/4h/1h.
    Returns (DataFrame|None, message).
    Columns: Close, Volume. Index: UTC-naive DatetimeIndex.
    """
    # yfinance intraday requires period-based history; cap period to 730d to be safe
    period_days = max(5, min(lookback_days + 5, 730))
    period_arg = f"{period_days}d"

    for attempt in range(3):
        try:
            # Use history for all intervals (works for 1d/4h/1h)
            df = yf.Ticker(ticker).history(
                period=period_arg, interval=interval, auto_adjust=True
            )

            if df is None or df.empty:
                msg = f"{ticker}: empty"
            else:
                close, vol = _extract_close_volume(df)
                if close is None or close.dropna().empty:
                    msg = f"{ticker}: no close"
                else:
                    out = pd.DataFrame({
                        "Close": pd.to_numeric(close, errors="coerce"),
                        "Volume": pd.to_numeric(vol, errors="coerce") if vol is not None else pd.Series(index=close.index, dtype=float)
                    }).dropna(how="all")

                    # normalize index to UTC-naive
                    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
                        out.index = out.index.tz_convert("UTC").tz_localize(None)

                    if not out.empty:
                        return out, f"{ticker}: OK ({len(out)} rows)"
                    msg = f"{ticker}: empty after clean"

            if attempt == 2:
                return None, msg
            time.sleep(0.8 * (attempt + 1))  # light backoff
        except Exception as e:
            if attempt == 2:
                return None, f"{ticker}: FAILED: {type(e).__name__}"
            time.sleep(0.8 * (attempt + 1))

    return None, f"{ticker}: unknown error"


@st.cache_data(ttl=3600, show_spinner=False)
def build_panel(tickers: List[str], interval: str, lookback_days: int):
    cols = {}
    diags = []
    for t in tickers:
        df, msg = fetch_crypto_series(t, interval, lookback_days)
        if df is None:
            diags.append({"Ticker": t, "Status": "FAIL", "Msg": msg, "Rows": 0})
            continue
        diags.append({"Ticker": t, "Status": "OK", "Msg": msg, "Rows": len(df)})
        cols[t] = df.rename(columns={"Close": f"Close_{t}", "Volume": f"Volume_{t}"})

    diag_df = pd.DataFrame(diags)

    if not cols:
        return pd.DataFrame(), diag_df

    panel = pd.concat(cols.values(), axis=1).sort_index()
    panel = panel.replace([np.inf, -np.inf], np.nan).ffill(limit=2)
    return panel, diag_df


# ============================== Cointegration ==============================

def _fit_coint(px: pd.Series, py: pd.Series):
    """
    OLS y = α + β x; residual = y - (α + βx); ADF on residual (no trend).
    Returns (coint_namespace, pval, (x,y)) or (None, nan, None).
    """
    x = _safe_series(px, "x")
    y = _safe_series(py, "y")
    y, x = _align_xy(y, x)
    if y is None or len(y) < 60:
        return None, np.nan, None

    X = add_constant(x.values.reshape(-1, 1), has_constant="add")
    model = OLS(y.values, X).fit()
    alpha, beta = map(float, model.params)
    spread = pd.Series(y.values - (alpha + beta * x.values), index=y.index, name="spread")

    try:
        pval = float(adfuller(spread.values, regression="n", autolag="AIC")[1])
    except Exception:
        pval = np.nan

    return SimpleNamespace(alpha=alpha, beta=beta, spread=spread), pval, (x, y)


# ============================== Backtest ==============================

def run_backtest(ca: pd.Series, cb: pd.Series, cfg: dict):
    """
    Anchored-mean trading: entry when z = (spread - μ_train) / σ_test crosses ±k;
    exit when z crosses 0. PnL on (Δy - β Δx) / (1+|β|) with costs.
    """
    out = SimpleNamespace()
    coint, pval, xy = _fit_coint(ca, cb)
    if coint is None or xy is None:
        return None, np.nan

    x, y = xy
    out.alpha = float(coint.alpha)
    out.beta = float(coint.beta)
    out.pval = float(pval)
    out.has_coint = bool(pval <= cfg["adf_threshold"])

    # residual series
    spread = pd.Series(y.values - (out.alpha + out.beta * x.values), index=y.index)

    # train/test split
    split = int(len(spread) * cfg["train_frac"])
    test_idx = spread.index[split:]
    if len(test_idx) < cfg["roll_win"] + 10:
        return None, pval

    # ECM on test window (diagnostic)
    ecm = _ecm_on_window(out.alpha, out.beta, x, y, test_idx)

    # anchored mean from TRAIN residuals (no leakage)
    mu_anchor = float(spread.iloc[:split].mean())

    # test window series
    spr_test = spread.loc[test_idx]
    std = spr_test.rolling(cfg["roll_win"], min_periods=max(5, cfg["roll_win"] // 3)).std()
    std = std.replace(0, np.nan).bfill().ffill()

    # returns of legs (test window)
    rx = _pct_returns(x).reindex(test_idx)
    ry = _pct_returns(y).reindex(test_idx)
    rets = pd.concat([rx, ry], axis=1, keys=["x", "y"]).dropna()

    # strict alignment
    idx = rets.index.intersection(spr_test.index).intersection(std.index)
    if len(idx) < 50:
        return None, pval

    spr = spr_test.loc[idx]
    std = std.loc[idx]
    z = (spr - mu_anchor) / std

    # signals on z-score (exit at z=0)
    k = cfg["entry_sigma"]
    pos = pd.Series(0, index=idx, dtype=int)
    state = 0
    prev_z = None
    trade_log = []

    for t in idx:
        zt = float(z.loc[t])
        action = symbol = color = None

        if state == 0:
            if zt >= k:
                state = -1
                action, symbol, color = "SHORT SPREAD", "triangle-down", "red"
            elif zt <= -k:
                state = +1
                action, symbol, color = "LONG SPREAD", "triangle-up", "green"
        else:
            if prev_z is not None and ((state == 1 and prev_z < 0 <= zt) or (state == -1 and prev_z > 0 >= zt)):
                state = 0
                action, symbol, color = "EXIT", "circle", "black"

        pos.loc[t] = state
        if action and cfg["show_markers"]:
            trade_log.append((t, float(spr.loc[t]), int(state), action, symbol, color))
        prev_z = zt

    # pnl and metrics
    notional = 1.0 + abs(out.beta)
    gross = pos.shift(1) * (rets.loc[idx, "y"] - out.beta * rets.loc[idx, "x"]) / notional
    turnover = pos.diff().abs().fillna(0)
    cost = turnover * (cfg["commission_bps"] + cfg["slippage_bps"]) / 10_000.0
    net = (gross - cost).fillna(0.0)

    equity = (1.0 + net).cumprod() - 1.0
    dd = _drawdown(equity)

    per_year = 365.0 if cfg["interval"] == "1d" else 365.0 * (24 if cfg["interval"] == "1h" else 6)  # ~4h≈6 bars/day
    mu, sigma = float(net.mean()), float(net.std())
    sharpe = (mu / sigma * np.sqrt(per_year)) if sigma > 0 else 0.0
    neg_std = float(net[net < 0].std())
    sortino = (mu / neg_std * np.sqrt(per_year)) if neg_std > 0 else 0.0
    total_ret = float(equity.iloc[-1]) if len(equity) else 0.0
    cagr = (1 + total_ret) ** (per_year / max(1, len(net))) - 1 if len(net) else 0.0

    out.spread = spr
    out.std = std
    out.mu = mu_anchor
    out.pos = pos
    out.equity = equity
    out.dd = dd
    out.trade_log = trade_log
    out.metrics = {
        "Total Return": total_ret,
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": float(dd.min()) if len(dd) else 0.0,
        "Win Rate": float((net[pos.shift(1) != 0] > 0).mean()) if (pos.shift(1) != 0).any() else 0.0,
        "Trades": int(turnover.sum() // 2),
        "Avg Trade Len (bars)": float(pos.groupby((pos != pos.shift()).cumsum()).size().mean()) if len(pos) else 0.0,
        "Exposure": float(pos.abs().mean()) if len(pos) else 0.0,
        "Test Bars": int(len(net)),
    }
    out.ecm = ecm
    out.half_life = _half_life(spr)
    return out, pval


# ============================== Plotting ==============================

def _plot_pair(a: str, b: str, res: SimpleNamespace, entry_sigma: float):
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=(f"Spread: {b} − α − β·{a}", "Position (−1/0/+1)", "Equity", "Drawdown"),
    )

    # Spread + anchored bands
    fig.add_trace(go.Scatter(x=res.spread.index, y=res.spread, name="Spread",
                             line=dict(color="#2563eb", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=res.std.index, y=res.mu + entry_sigma * res.std, name="+kσ",
                             line=dict(color="#ef4444", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=res.std.index, y=res.mu - entry_sigma * res.std, name="-kσ",
                             line=dict(color="#ef4444", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=res.spread.index, y=[res.mu] * len(res.spread), name="μ (train)",
                             line=dict(color="#f59e0b", dash="dot")), row=1, col=1)

    # Trade markers
    for t, s, _, action, symbol, color in res.trade_log:
        fig.add_trace(go.Scatter(x=[t], y=[s], mode="markers",
                                 marker=dict(symbol=symbol, size=11, color=color),
                                 showlegend=False), row=1, col=1)

    # Position
    fig.add_trace(go.Scatter(x=res.pos.index, y=res.pos, name="Position",
                             line=dict(color="#7c3aed")), row=2, col=1)
    fig.update_yaxes(range=[-1.2, 1.2], tickvals=[-1, 0, 1],
                     ticktext=["SHORT", "FLAT", "LONG"], row=2, col=1)

    # Equity
    fig.add_trace(go.Scatter(x=res.equity.index, y=res.equity, name="Equity",
                             line=dict(color="#16a34a")), row=3, col=1)

    # Drawdown
    fig.add_trace(go.Scatter(x=res.dd.index, y=res.dd, name="Drawdown",
                             fill="tozeroy", line=dict(color="rgba(239,68,68,0.85)")), row=4, col=1)

    fig.update_layout(height=900, template="plotly_white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.05, x=1.0, xanchor="right"))
    return fig


# ============================== Main UI ==============================

def main():
    st.set_page_config(page_title="Crypto Pairs", layout="wide")
    st.title("Crypto Pairs")
    st.caption("Scanner • Cointegration • ECM • Half-life • Anchored-mean backtester")

    # -------- Sidebar --------
    with st.sidebar:
        st.subheader("Universe")
        default_tickers = "BTC-USD, ETH-USD, SOL-USD, DOT-USD, ATOM-USD, XRP-USD, LTC-USD"
        raw = st.text_area("Tickers (-USD)", default_tickers, height=90, key="tickers_input")
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

        st.markdown("---")
        st.subheader("Timeframe")
        interval = st.selectbox("Interval", ["1d", "4h", "1h"], index=0,
                                help="Crypto supports 1h/4h/1d on yfinance.")
        lookback = st.slider("Lookback (days)", 90, 1500, 365, 10)

        st.markdown("---")
        st.subheader("Strategy")
        adf_thr = st.slider("Max ADF p-value", 0.01, 0.20, 0.05, 0.01, key="adf")
        entry_sigma = st.slider("Entry band (k·σ)", 1.0, 5.0, 2.0, 0.1, key="entry")
        roll_win = st.slider("Rolling σ window", 20, 300, 120, 5, key="roll")
        train_frac = st.slider("Train fraction", 0.4, 0.9, 0.6, 0.05, key="train")
        show_markers = st.checkbox("Show trade markers", True, key="markers")
        comm_bps = st.slider("Commission (bps)", 0.0, 50.0, 5.0, 1.0, key="comm")
        slip_bps = st.slider("Slippage (bps)", 0.0, 30.0, 2.0, 1.0, key="slip")
        top_n = st.slider("Show top N", 3, 30, 10, 1, key="topn")

        run_scan = st.button("Scan universe", type="primary", use_container_width=True, key="scan_btn")

    cfg = {
        "adf_threshold": float(adf_thr),
        "entry_sigma": float(entry_sigma),
        "roll_win": int(roll_win),
        "train_frac": float(train_frac),
        "commission_bps": float(comm_bps),
        "slippage_bps": float(slip_bps),
        "show_markers": bool(show_markers),
        "interval": interval,
    }

    # -------- Data fetch --------
    with st.spinner(f"Downloading data ({interval}, {lookback} days)…"):
        panel, diag = build_panel(tickers, interval, lookback)

    if not diag.empty:
        with st.expander("Download Diagnostics", expanded=False):
            st.dataframe(diag[["Ticker", "Status", "Msg", "Rows"]].fillna(""),
                         use_container_width=True)

    if panel.empty:
        st.error("No data downloaded. Try: BTC-USD, ETH-USD, SOL-USD, DOT-USD")
        return

    # -------- Scan --------
    scan_df = None
    if run_scan:
        rows = []
        prog = st.progress(0.0)
        total = max(1, len(tickers) * (len(tickers) - 1) // 2)
        step = 0

        for a, b in combinations(tickers, 2):
            step += 1
            prog.progress(step / total)
            ca = panel.get(f"Close_{a}")
            cb = panel.get(f"Close_{b}")
            if ca is None or cb is None:
                continue
            bt, pval = run_backtest(ca, cb, cfg)
            if bt is None:
                continue

            rows.append({
                "Pair": f"{a}/{b}",
                "ADF p": pval,
                "β": bt.beta,
                "Half-life (bars)": bt.half_life,
                "ECM φ (speed)": bt.ecm["phi"],
                "ECM φ p": bt.ecm["phi_p"],
                "Sharpe": bt.metrics["Sharpe"],
                "Sortino": bt.metrics["Sortino"],
                "Total Return": bt.metrics["Total Return"],
                "Trades": bt.metrics["Trades"],
            })

        prog.empty()

        if rows:
            scan_df = pd.DataFrame(rows)
            scan_df = scan_df.sort_values(["ADF p", "Sharpe"], ascending=[True, False])
            fmt = scan_df.copy()
            fmt["ADF p"] = fmt["ADF p"].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
            fmt["Half-life (bars)"] = fmt["Half-life (bars)"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
            fmt["ECM φ (speed)"] = fmt["ECM φ (speed)"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
            fmt["ECM φ p"] = fmt["ECM φ p"].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
            fmt["Sharpe"] = fmt["Sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
            fmt["Sortino"] = fmt["Sortino"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
            fmt["Total Return"] = fmt["Total Return"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
            st.subheader("Scanner Results")
            st.dataframe(fmt.head(top_n), use_container_width=True)
            st.session_state["scan_results"] = scan_df
        else:
            st.info("No qualifying pairs at current thresholds.")
            st.session_state.pop("scan_results", None)

    # -------- Inspect one pair --------
    st.markdown("### Inspect pair")
    choices = []
    if "scan_results" in st.session_state:
        choices = st.session_state["scan_results"]["Pair"].tolist()
    if not choices:
        # fallback to all pair combos
        choices = [f"{a}/{b}" for a, b in combinations(tickers, 2)]

    if not choices:
        st.info("Add more tickers to inspect.")
        return

    pick = st.selectbox("Select pair", choices, index=0, key="inspect_pair")

    a, b = pick.split("/")
    ca, cb = panel.get(f"Close_{a}"), panel.get(f"Close_{b}")
    if ca is None or cb is None:
        st.warning("Missing price series for this pair.")
        return

    with st.spinner("Analyzing selected pair…"):
        bt, pval = run_backtest(ca, cb, cfg)

    if bt is None:
        st.warning("Not enough aligned data for this pair under current settings.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ADF p", f"{pval:.2%}")
    c2.metric("β", f"{bt.beta:.3f}")
    c3.metric("Sharpe", f"{bt.metrics['Sharpe']:.2f}")
    c4.metric("Total Return", f"{bt.metrics['Total Return']:.1%}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Half-life (bars)", f"{bt.half_life:.2f}" if pd.notna(bt.half_life) else "—")
    c6.metric("ECM φ (speed)", f"{bt.ecm['phi']:.4f}" if pd.notna(bt.ecm["phi"]) else "—")
    c7.metric("ECM φ p", f"{bt.ecm['phi_p']:.2%}" if pd.notna(bt.ecm["phi_p"]) else "—")

    st.plotly_chart(_plot_pair(a, b, bt, cfg["entry_sigma"]), use_container_width=True)


# Streamlit will call main() when this page is visited by your multipage app.
