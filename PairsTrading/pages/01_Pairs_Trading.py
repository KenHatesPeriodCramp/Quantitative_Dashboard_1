# app.py
# =============================================================================
# THAI PAIRS TRADING – FINAL PORTFOLIO MANAGER EDITION
# Trade-Ready Scanner at Bottom | ADF in % | Hedge Ratio Prominent
# =============================================================================
import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from types import SimpleNamespace
import warnings

warnings.filterwarnings("ignore")

def main():
    # ---------------------------- Page & Style ----------------------------
    st.title("Pairs Trading Portfolio Dashboard")
    st.caption("Cointegration-based Pairs Trading | σ-Band Entry | Zero-Cross Exit | Thai Market")

    # Custom CSS
    st.markdown("""
        <style>
        .stButton > button {width: 100%;}
        .metric-card {
            background-color: #f0f2f6; border-radius: 8px; padding: 10px;
            text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .metric-label {font-size: 14px; color: #555;}
        .metric-value {font-size: 24px; font-weight: bold;}
        .positive {color: #00CC00;}
        .negative {color: #FF0000;}
        .neutral {color: #FFA500;}
        .hedge-badge {background-color: #4CAF50; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold;}
        .ready-badge {background-color: #2196F3; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold;}
        .adf-cell {font-weight: bold;}
        </style>
    """, unsafe_allow_html=True)

    # ---------------------------- Universe ----------------------------
    DEFAULT_PAIRS = [
        ["KBANK.BK", "SCB.BK"], ["KBANK.BK", "KTB.BK"], ["SCB.BK", "KTB.BK"],
        ["KBANK.BK", "BBL.BK"], ["SCB.BK", "BBL.BK"],
        ["PTT.BK", "PTTEP.BK"], ["PTTEP.BK", "GULF.BK"], ["PTT.BK", "EGCO.BK"],
        ["PTTGC.BK", "IVL.BK"], ["PTTGC.BK", "SCC.BK"],
        ["KCE.BK", "HANA.BK"], ["KCE.BK", "CCET.BK"], ["HANA.BK", "CCET.BK"],
        ["CPALL.BK", "CRC.BK"], ["CPALL.BK", "BJC.BK"], ["CRC.BK", "BJC.BK"],
        ["LH.BK", "AWC.BK"], ["BDMS.BK", "BH.BK"],
        ["ADVANC.BK", "TRUE.BK"],
    ]

    # ---------------------------- Sidebar ----------------------------
    with st.sidebar:
        st.header("Pair Configuration")
        pair_labels = [f"{a} vs {b}" for a, b in DEFAULT_PAIRS]
        idx = st.selectbox("Select Pair", range(len(pair_labels)), format_func=lambda i: pair_labels[i])
        STOCK_1, STOCK_2 = DEFAULT_PAIRS[idx]

        st.markdown("---")
        st.subheader("Timeframes")
        use_1d = st.checkbox("Daily (1D)", value=True)
        use_1h = st.checkbox("Hourly (1H)", value=True)
        TIMEFRAMES = [tf for tf, flag in (("1d", use_1d), ("1h", use_1h)) if flag]
        if not TIMEFRAMES:
            st.warning("Select at least one timeframe.")

        st.markdown("---")
        st.subheader("Data Parameters")
        LOOKBACK_DAYS = st.slider("Lookback Period (days)", 180, 1095, 600)
        TRAIN_FRACTION = st.slider("Training Data Fraction", 0.4, 0.8, 0.6, 0.05)

        st.subheader("Signal Parameters")
        c1, c2 = st.columns(2)
        with c1:
            ENTRY_SIGMA_1D = st.number_input("1D Entry σ", 0.5, 5.0, 1.5, 0.1)
            ROLLING_WINDOW_1D = st.number_input("1D Rolling Window", 20, 300, 60, 5)
        with c2:
            ENTRY_SIGMA_1H = st.number_input("1H Entry σ", 0.5, 10.0, 3.0, 0.5)
            ROLLING_WINDOW_1H = st.number_input("1H Rolling Window", 50, 600, 200, 10)

        st.subheader("Transaction Costs")
        COMMISSION_BPS = st.slider("Commission (bps)", 0.0, 50.0, 15.0, 1.0)
        SLIPPAGE_BPS = st.slider("Slippage (bps)", 0.0, 20.0, 5.0, 1.0)

        st.subheader("Advanced Options")
        REQUIRE_COINTEGRATION = st.checkbox("Require ADF p-value ≤ 0.05", value=True)
        SHOW_MARKERS = st.checkbox("Show Trade Markers", value=True)
        EXPORT_HTML = st.checkbox("Enable HTML Export", value=True)

        st.markdown("---")
        st.subheader("Custom Pair")
        c_a, c_b = st.columns(2)
        with c_a:
            custom_a = st.text_input("Stock A", value=STOCK_1)
        with c_b:
            custom_b = st.text_input("Stock B", value=STOCK_2)
        use_custom = st.checkbox("Use Custom Pair", value=False)
        if use_custom:
            STOCK_1, STOCK_2 = custom_a.strip().upper(), custom_b.strip().upper()

        refresh = st.button("Run Analysis / Refresh")

    ENTRY_SIGMA = {"1d": ENTRY_SIGMA_1D, "1h": ENTRY_SIGMA_1H}
    ROLLING_WINDOW = {"1d": ROLLING_WINDOW_1D, "1h": ROLLING_WINDOW_1H}

    # ---------------------------- Data Fetching ----------------------------
    @st.cache_data(ttl=3600, show_spinner=False)
    def fetch_prices(sym: str, interval: str, lookback: int) -> pd.Series | None:
        end = datetime.now()
        start = end - timedelta(days=lookback + 60)
        try:
            data = yf.download(sym, start=start, end=end, interval=interval,
                               progress=False, auto_adjust=True)
            if data.empty:
                return None
            close = data['Close'] if 'Close' in data.columns else data.xs('Close', axis=1, level=0, drop_level=True)
            s = close.dropna()
            if s.empty:
                return None
            s = s.tz_localize('UTC') if s.index.tz is None else s.tz_convert('UTC')
            s.name = sym
            return s
        except Exception:
            return None

    @st.cache_data(ttl=3600, show_spinner=False)
    def get_data_safe(stock_1: str, stock_2: str, interval: str = "1h", lookback_days: int = 365):
        s1 = fetch_prices(stock_1, interval, lookback_days)
        s2 = fetch_prices(stock_2, interval, lookback_days)
        if s1 is None or s2 is None:
            return None, None
        df = pd.concat([s1, s2], axis=1, join="inner")
        if df.empty:
            return None, None
        df.columns = [stock_1, stock_2]
        return df[stock_1], df[stock_2]

    # ---------------------------- Cointegration ----------------------------
    def cointegration_test_clean(px: pd.Series, py: pd.Series, sx: str, sy: str):
        X = sm.add_constant(px.values)
        ols = sm.OLS(py.values, X).fit()
        alpha, beta = ols.params
        spread = py.values - (alpha + beta * px.values)
        adf_p = adfuller(spread, regression='n', autolag='AIC')[1]
        return SimpleNamespace(alpha=alpha, beta=beta, spread=pd.Series(spread, index=px.index)), adf_p

    # ---------------------------- Backtest ----------------------------
    def backtest_zero_exit(px, py, sx, sy, coint, interval):
        entry_sigma = ENTRY_SIGMA[interval]
        window = ROLLING_WINDOW[interval]
        df = pd.concat([px, py], axis=1).dropna()
        df.columns = [sx, sy]
        split_idx = int(len(df) * TRAIN_FRACTION)
        test_df = df.iloc[split_idx:]
        if len(test_df) < window:
            return None

        spread_test = test_df[sy] - (coint.alpha + coint.beta * test_df[sx])
        roll_std = spread_test.rolling(window, min_periods=1).std()
        rets = test_df.pct_change().dropna()
        common_index = spread_test.index.intersection(rets.index)
        if len(common_index) == 0:
            return None

        spread = spread_test.reindex(common_index)
        std = roll_std.reindex(common_index)
        test_ret = rets.reindex(common_index)
        upper_band = +entry_sigma * std
        lower_band = -entry_sigma * std

        pos = pd.Series(0, index=common_index, dtype=int)
        current = 0
        prev_s = None
        trade_log = []

        for idx in common_index:
            i = pos.index.get_loc(idx)
            s = spread.loc[idx]
            ub = upper_band.loc[idx]
            lb = lower_band.loc[idx]
            action = symbol = color = None

            if current == 0:
                if s > ub:
                    current = -1
                    action, symbol, color = "SHORT SPREAD", 'triangle-down', 'red'
                elif s < lb:
                    current = +1
                    action, symbol, color = "LONG SPREAD", 'triangle-up', 'green'
            elif prev_s is not None:
                if (current == 1 and prev_s < 0 and s >= 0) or \
                   (current == -1 and prev_s > 0 and s <= 0):
                    current = 0
                    action, symbol, color = "EXIT", 'circle', 'black'

            pos.iloc[i] = current
            if action:
                trade_log.append((idx, float(s), int(current), action, symbol, color))
            prev_s = s

        spread_ret = test_ret[sy] - coint.beta * test_ret[sx]
        pnl_gross = pos.shift(1) * spread_ret
        turnover = pos.diff().abs().fillna(0)
        cost = turnover * (COMMISSION_BPS + SLIPPAGE_BPS) / 10_000
        pnl_net = pnl_gross - cost
        equity = (1 + pnl_net).cumprod() - 1

        per_yr = {'1h': 365*24, '1d': 245}.get(interval, 245)
        tot = equity.iloc[-1]
        cagr = (1 + tot) ** (per_yr / len(pnl_net)) - 1 if len(pnl_net) > 0 else 0
        sharpe = pnl_net.mean() / pnl_net.std() * np.sqrt(per_yr) if pnl_net.std() > 0 else 0.0
        down = pnl_net[pnl_net < 0]
        sortino = (pnl_net.mean() / down.std() * np.sqrt(per_yr)) if len(down) > 0 and down.std() > 0 else 0.0
        dd = ((1 + equity) / (1 + equity).cummax() - 1).min() if len(equity) > 0 else 0.0
        in_trade = pos.shift(1) != 0
        win_rate = float((pnl_net[in_trade] > 0).mean()) if in_trade.any() else 0.0
        avg_trade_len = (pos.groupby((pos != pos.shift()).cumsum()).size().mean()) if len(pos) > 0 else 0
        exposure = (pos.abs().mean()) if len(pos) > 0 else 0.0

        metrics = {
            'Total Return': tot,
            'CAGR': cagr,
            'Sharpe Ratio': sharpe,
            'Sortino Ratio': sortino,
            'Max Drawdown': dd,
            'Win Rate': win_rate,
            'Trades': int(turnover.sum() // 2),
            'Avg Trade Length (bars)': avg_trade_len,
            'Exposure': exposure,
            'Test Bars': len(test_df)
        }

        return SimpleNamespace(
            spread=spread, std=std, pos=pos, equity=equity,
            metrics=metrics, trade_log=trade_log, hedge_beta=coint.beta, alpha=coint.alpha
        )

    # ---------------------------- Run Analysis ----------------------------
    def run_analysis():
        results = {}
        adf_table = []
        prog = st.progress(0.0)
        status = st.empty()

        for i, tf in enumerate(TIMEFRAMES):
            status.info(f"Analyzing {tf.upper()} for {STOCK_1} vs {STOCK_2} …")
            p1, p2 = get_data_safe(STOCK_1, STOCK_2, interval=tf, lookback_days=LOOKBACK_DAYS)
            if p1 is None or len(p1) < max(ROLLING_WINDOW[tf] + 5, 50):
                st.warning(f"{tf.upper()}: Insufficient data.")
                prog.progress((i + 1) / max(1, len(TIMEFRAMES)))
                continue

            coint, pval = cointegration_test_clean(p1, p2, STOCK_1, STOCK_2)
            adf_table.append({"Timeframe": tf.upper(), "ADF p-value": round(pval, 6)})

            if REQUIRE_COINTEGRATION and pval > 0.05:
                st.info(f"{tf.upper()}: Not cointegrated (p={pval:.4f})")
                prog.progress((i + 1) / max(1, len(TIMEFRAMES)))
                continue

            res = backtest_zero_exit(p1, p2, STOCK_1, STOCK_2, coint, tf)
            if res:
                results[tf] = res

            prog.progress((i + 1) / max(1, len(TIMEFRAMES)))

        status.empty()
        prog.empty()
        return results, pd.DataFrame(adf_table) if adf_table else pd.DataFrame(columns=["Timeframe", "ADF p-value"])

    # ---------------------------- Trigger Run ----------------------------
    results_key = (
        STOCK_1, STOCK_2, tuple(TIMEFRAMES), LOOKBACK_DAYS, TRAIN_FRACTION,
        ENTRY_SIGMA_1D, ENTRY_SIGMA_1H, ROLLING_WINDOW_1D, ROLLING_WINDOW_1H,
        COMMISSION_BPS, SLIPPAGE_BPS, REQUIRE_COINTEGRATION
    )
    if refresh or "results_key" not in st.session_state or st.session_state["results_key"] != results_key:
        results, adf_df = run_analysis()
        st.session_state["results"] = results
        st.session_state["adf_df"] = adf_df
        st.session_state["results_key"] = results_key
    else:
        results = st.session_state["results"]
        adf_df = st.session_state["adf_df"]

    # ---------------------------- Scan All Pairs for Trade Readiness ----------------------------
    @st.cache_data(ttl=1800)
    def scan_trade_ready_pairs():
        ready = []
        for pair in DEFAULT_PAIRS:
            s1, s2 = pair
            for tf in ["1d", "1h"]:
                p1, p2 = get_data_safe(s1, s2, interval=tf, lookback_days=LOOKBACK_DAYS)
                if p1 is None or len(p1) < 100:
                    continue
                coint, pval = cointegration_test_clean(p1, p2, s1, s2)
                if pval > 0.05:
                    continue
                res = backtest_zero_exit(p1, p2, s1, s2, coint, tf)
                if res is None:
                    continue
                last_pos = res.pos.iloc[-1]
                last_s = res.spread.iloc[-1]
                std = res.std.iloc[-1]
                band = ENTRY_SIGMA[tf] * std
                signal = "LONG" if last_s < -band else "SHORT" if last_s > band else "FLAT"
                if signal != "FLAT":
                    ready.append({
                        "Pair": f"{s1} vs {s2}",
                        "Timeframe": tf.upper(),
                        "Signal": signal,
                        "Hedge β": f"{res.hedge_beta:.3f}",
                        "Spread": f"{last_s:+.3f}",
                        "±σ": f"±{band:.3f}",
                        "ADF p-value": f"{pval:.2%}"
                    })
        return pd.DataFrame(ready).sort_values("ADF p-value")

    # ---------------------------- Dashboard ----------------------------
    if len(results) == 0:
        st.info("No qualifying timeframes. Adjust parameters and retry.")
    else:
        # === Hedge Ratio & Current Position (Explicit) ===
        st.markdown("### **Hedge Ratio & Current Signal**")
        hedge_cols = st.columns(len(results))
        for col, (tf, r) in zip(hedge_cols, results.items()):
            with col:
                beta = r.hedge_beta
                last_s = r.spread.iloc[-1]
                std = r.std.iloc[-1]
                band = ENTRY_SIGMA[tf] * std
                signal = "LONG SPREAD" if last_s < -band else "SHORT SPREAD" if last_s > band else "FLAT"
                st.markdown(f"""
                <div class='metric-card' style='border-left: 6px solid {"#1f77b4" if tf=="1d" else "#d62728"};'>
                    <div class='metric-label'><b>{tf.upper()}</b> Hedge Ratio (β)</div>
                    <div class='hedge-badge'>{beta:.3f}</div>
                    <div style='margin-top:8px; font-size:14px;'>
                        <b>Position:</b> <span style='color: {"green" if signal=="LONG SPREAD" else "red" if signal=="SHORT SPREAD" else "gray"}'>{signal}</span><br>
                        <b>Spread:</b> {last_s:+.3f} | <b>±{ENTRY_SIGMA[tf]}σ:</b> ±{band:.3f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # === Live Metrics Overview ===
        st.subheader("Live Portfolio Metrics")
        live_cols = st.columns(len(results))
        colors = {'1d': '#1f77b4', '1h': '#d62728'}
        for col, (tf, r) in zip(live_cols, results.items()):
            with col:
                st.markdown(f"<div class='metric-card' style='border-left: 4px solid {colors[tf]};'>"
                            f"<div class='metric-label'>{tf.upper()} Total Return</div>"
                            f"<div class='metric-value {'positive' if r.metrics['Total Return'] > 0 else 'negative'}'>{r.metrics['Total Return']:.1%}</div>"
                            f"</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-card' style='border-left: 4px solid {colors[tf]};'>"
                            f"<div class='metric-label'>Sharpe Ratio</div>"
                            f"<div class='metric-value'>{r.metrics['Sharpe Ratio']:.2f}</div>"
                            f"</div>", unsafe_allow_html=True)

        # === Interactive Charts (with Drawdown under Equity) ===
        st.subheader("Interactive Charts")
        fig_plotly = make_subplots(
            rows=4, cols=len(results),  # 4 rows now
            subplot_titles=[f"{tf.upper()} - Spread" for tf in results] +
                           [f"{tf.upper()} - Position" for tf in results] +
                           [f"{tf.upper()} - Equity Curve" for tf in results] +
                           [f"{tf.upper()} - Drawdown" for tf in results],
            vertical_spacing=0.07, shared_xaxes=True,
            row_heights=[0.34, 0.22, 0.24, 0.20]
        )

        live_lines = []
        for tf, r in results.items():
            last = r.spread.index[-1].strftime('%Y-%m-%d %H:%M')
            spr = float(r.spread.iloc[-1])
            std = float(r.std.iloc[-1])
            band = ENTRY_SIGMA[tf] * std
            pos_name = ['FLAT', 'LONG SPREAD', 'SHORT SPREAD'][int(r.pos.iloc[-1]) + 1]
            eq = float(r.equity.iloc[-1])
            live_lines.append(
                f"<b>{tf.upper()} @ {last}</b> | β: {r.hedge_beta:.3f} | Spread: {spr:+.3f} | ±{ENTRY_SIGMA[tf]}σ: ±{band:.3f} | Pos: <b>{pos_name}</b> | Eq: {eq:+.1%}"
            )

        live_text = "<br>".join(live_lines)
        fig_plotly.update_layout(
            title={
                'text': f"<b>Pair: {STOCK_1} vs {STOCK_2}</b><br><span style='font-size:13px;'>{live_text}</span>",
                'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'
            },
            height=980, hovermode='x unified', template='plotly_white',
            margin=dict(t=180, l=50, r=50, b=50)
        )

        for idx, (tf, r) in enumerate(results.items()):
            col = idx + 1
            entry_sigma = ENTRY_SIGMA[tf]

            # Spread
            fig_plotly.add_trace(go.Scatter(x=r.spread.index, y=r.spread, name=f'Spread {tf}',
                                            line=dict(color=colors[tf])), row=1, col=col)
            fig_plotly.add_trace(go.Scatter(x=r.spread.index, y=+entry_sigma*r.std,
                                            line=dict(dash='dash', color='red'), showlegend=False), row=1, col=col)
            fig_plotly.add_trace(go.Scatter(x=r.spread.index, y=-entry_sigma*r.std,
                                            line=dict(dash='dash', color='red'), showlegend=False), row=1, col=col)
            fig_plotly.add_hline(y=0, line=dict(color='orange', width=2), row=1, col=col)

            # Trade markers
            if SHOW_MARKERS:
                for date, s_val, _, action, symbol, color in r.trade_log:
                    fig_plotly.add_trace(go.Scatter(x=[date], y=[s_val], mode='markers',
                                                    marker=dict(symbol=symbol, size=12, color=color),
                                                    name=action, showlegend=False), row=1, col=col)

            # Position
            fig_plotly.add_trace(go.Scatter(x=r.pos.index, y=r.pos, fill='tozeroy', name=f'Position {tf}',
                                            line=dict(color=colors[tf]),
                                            fillcolor='rgba(0,204,0,0.2)' if r.pos.mean() > 0 else 'rgba(255,0,0,0.2)'),
                                 row=2, col=col)
            fig_plotly.update_yaxes(range=[-1.2, 1.2], tickvals=[-1, 0, 1],
                                    ticktext=['SHORT SPREAD', 'FLAT', 'LONG SPREAD'], row=2, col=col)

            # Equity
            fig_plotly.add_trace(go.Scatter(x=r.equity.index, y=r.equity,
                                            name=f'Equity {tf}', line=dict(color=colors[tf])), row=3, col=col)

            # Drawdown (from equity)
            dd_series = (1 + r.equity) / (1 + r.equity).cummax() - 1
            fig_plotly.add_trace(
                go.Scatter(
                    x=dd_series.index,
                    y=dd_series,
                    name=f'Drawdown {tf}',
                    fill='tozeroy',
                    line=dict(color=colors[tf])
                ),
                row=4, col=col
            )
            # Zero line for drawdown
            fig_plotly.add_hline(y=0, line=dict(color='gray', width=1), row=4, col=col)
            # Nice y-axis bounds for drawdown
            min_dd = float(dd_series.min()) if len(dd_series) else -0.01
            fig_plotly.update_yaxes(range=[min(-0.01, min_dd * 1.1), 0.0], tickformat=".0%", row=4, col=col)

        st.plotly_chart(fig_plotly, use_container_width=True)

        # === Performance Table ===
        st.subheader("Detailed Performance Metrics")
        perf_df = pd.DataFrame({
            tf.upper(): {
                k: f"{v:.1%}" if k in ['Total Return', 'CAGR', 'Max Drawdown', 'Win Rate', 'Exposure'] else
                f"{v:.2f}" if k in ['Sharpe Ratio', 'Sortino Ratio'] else
                f"{v:.1f}" if k == 'Avg Trade Length (bars)' else
                f"{int(v)}"
                for k, v in r.metrics.items()
            } for tf, r in results.items()
        })

        styled = perf_df.style
        styled = styled.map(lambda val: f'color: {"green" if "%" in val and float(val.strip("%")) > 0 else "red"}',
                            subset=pd.IndexSlice[['Total Return', 'CAGR', 'Win Rate', 'Exposure'], :])
        styled = styled.map(lambda val: f'color: {"red" if "%" in val and float(val.strip("%")) < 0 else "green"}',
                            subset=pd.IndexSlice[['Max Drawdown'], :])
        st.dataframe(styled, use_container_width=True)

        # === Current Position Cards ===
        st.subheader("Current Positions")
        pos_cols = st.columns(len(results))
        for col, (tf, r) in zip(pos_cols, results.items()):
            with col:
                pos = int(r.pos.iloc[-1])
                if pos == 1:
                    st.markdown(f"<div class='metric-card positive'><b>{tf.upper()}</b><br>LONG {STOCK_2}<br>SHORT {STOCK_1}</div>", unsafe_allow_html=True)
                elif pos == -1:
                    st.markdown(f"<div class='metric-card negative'><b>{tf.upper()}</b><br>SHORT {STOCK_2}<br>LONG {STOCK_1}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='metric-card neutral'><b>{tf.upper()}</b><br>FLAT</div>", unsafe_allow_html=True)

        # === ADF Table (p-value in %) ===
        with st.expander("Cointegration Strength (ADF p-value)"):
            adf_df_display = adf_df.copy()
            adf_df_display["ADF p-value"] = adf_df_display["ADF p-value"].apply(lambda x: f"{x:.2%}")
            st.dataframe(adf_df_display.style.applymap(
                lambda x: 'color: green; font-weight: bold' if float(x.strip('%')) <= 5 else '',
                subset=["ADF p-value"]), use_container_width=True)

        # === Trade-Ready Pairs Scanner (BOTTOM) ===
        st.markdown("---")
        st.markdown("### Trade-Ready Pairs (Live Scanner)")
        with st.spinner("Scanning all pairs for live trade signals..."):
            ready_df = scan_trade_ready_pairs()
        if not ready_df.empty:
            st.success(f"**{len(ready_df)} active trade signals found**")
            st.dataframe(
                ready_df.style
                .applymap(lambda x: 'background-color: #e6ffe6; font-weight: bold' if x in ['LONG'] else '', subset=['Signal'])
                .applymap(lambda x: 'background-color: #ffe6e6; font-weight: bold' if x in ['SHORT'] else '', subset=['Signal'])
                .applymap(lambda x: 'color: green; font-weight: bold' if float(x.strip('%')) <= 5 else '', subset=['ADF p-value']),
                use_container_width=True
            )
        else:
            st.info("No pairs currently meet entry criteria.")

        # === Exports ===
        all_trades = []
        for tf, r in results.items():
            if not r.trade_log:
                continue
            df_t = pd.DataFrame(r.trade_log, columns=["Timestamp", "Spread", "Position After", "Action", "Symbol", "Color"])
            df_t["Timeframe"] = tf.upper()
            all_trades.append(df_t)
        if all_trades:
            trade_df = pd.concat(all_trades).sort_values("Timestamp")
            st.download_button("Download Trade Log (CSV)", trade_df.to_csv(index=False).encode('utf-8'),
                               file_name=f"trades_{STOCK_1}_{STOCK_2}.csv", mime="text/csv")

        if EXPORT_HTML:
            html_bytes = fig_plotly.to_html(include_plotlyjs='cdn')
            st.download_button("Download Dashboard (HTML)", data=html_bytes,
                               file_name=f"pairs_{STOCK_1}_{STOCK_2}.html", mime="text/html")

if __name__ == "__main__":
    main()
