import streamlit as st
from pathlib import Path
import importlib.util

# ============================================================
# CONFIG (must be first)
# ============================================================
st.set_page_config(
    page_title="Quantitative Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

# ============================================================
# SIDEBAR FIX PATCH (guaranteed visible)
# ============================================================
st.markdown("""
<style>
/* Always show the sidebar container */
[data-testid="stSidebar"] {
    visibility: visible !important;
    display: block !important;
}
section[data-testid="stSidebar"] > div:first-child {
    display: block !important;
}
/* Only hide Streamlit’s default multi-page nav */
[data-testid="stSidebarNav"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DISCOVER SUBPAGES (auto-load from /pages)
# ============================================================
pages_dir = Path(__file__).parent / "pages"
page_files = sorted(p for p in pages_dir.glob("[0-9][0-9]_*.py"))
pages = {f.stem.split("_", 1)[1].replace("_", " "): f for f in page_files}

# ============================================================
# GLOBAL CSS STYLES (layout + sidebar + landing)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

/* Base colors */
:root {
  --bg: #f8fafc;
  --text: #2c3e50;
  --muted: #6c757d;
  --border: #e9eef5;
  --accent: #1f77b4;
}

/* Sidebar container */
section[data-testid="stSidebar"] {
  background: var(--bg);
  border-right: 1px solid var(--border);
  font-family: 'Inter', sans-serif;
}

/* Sidebar content */
.q-sidebar {
  padding: 20px 16px 100px 16px;
  font-family: 'Inter', sans-serif;
}

/* Brand header */
.q-brand {
  background: white;
  border-radius: 14px;
  border: 1px solid var(--border);
  padding: 12px;
  margin-bottom: 16px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.q-logo {
  display: inline-block;
  width: 26px; height: 26px;
  background: linear-gradient(135deg,#5cc0ff,#1f77b4);
  border-radius: 6px;
  margin-right: 10px;
}
.q-title { font-weight: 700; font-size: 1.1rem; color: var(--text); }
.q-subtle { font-size: 0.85rem; color: #8391a2; }

/* Radio menu */
.q-radio [role="radiogroup"] {
  display: flex; flex-direction: column; gap: 8px;
}
.q-radio label {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 8px 12px;
  background: white;
  transition: all 0.15s ease;
}
.q-radio label:hover {
  transform: translateY(-1px);
  box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
.q-radio input:checked + div {
  color: var(--accent) !important;
  font-weight: 700 !important;
}

/* Footer */
.q-footer {
  position: sticky;
  bottom: 10px;
  margin-top: 40px;
  border-top: 1px solid var(--border);
  padding-top: 10px;
  font-size: 0.85rem;
  color: #8696a3;
  text-align: center;
}

/* Landing cards */
.zen-title {
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  font-size: 3rem;
  color: #2c3e50;
  text-align: center;
  margin: 0.4rem 0 0.5rem;
}
.zen-subtitle {
  font-family: 'Inter', sans-serif;
  font-weight: 300;
  font-size: 1.3rem;
  color: #5d6d7e;
  text-align: center;
  margin-bottom: 2rem;
}
.zen-card {
  background: linear-gradient(135deg, #fdfcfb 0%, #f8f9fa 100%);
  border-radius: 16px;
  padding: 2rem;
  border: 1px solid var(--border);
  box-shadow: 0 8px 24px rgba(0,0,0,0.05);
  transition: transform .2s;
}
.zen-card:hover {
  transform: translateY(-4px);
  box-shadow: 0 12px 32px rgba(0,0,0,0.1);
}
.zen-icon { font-size: 2.4rem; margin-bottom: 1rem; display: block; }
.zen-card h3 { font-weight: 600; margin-bottom: 0.6rem; color: var(--text); }
.zen-card p { color: var(--muted); font-size: 0.95rem; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR CONTENT (always visible)
# ============================================================
with st.sidebar:
    st.markdown('<div class="q-sidebar">', unsafe_allow_html=True)

    st.markdown("""
    <div class="q-brand">
        <div style="display:flex;align-items:center;">
            <span class="q-logo"></span>
            <div>
                <div class="q-title">Quantitative Dashboard</div>
                <div class="q-subtle">SET100 & Cryptocurrency • Quant Research</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="q-radio">', unsafe_allow_html=True)
    options = ["Overview"] + list(pages.keys())
    choice = st.radio("Select Strategy", options, index=0, key="nav", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="q-footer">Built with Streamlit • Data via yfinance</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# MAIN AREA
# ============================================================
if choice == "Overview":
    st.markdown('<div class="zen-title">Thai Quant</div>', unsafe_allow_html=True)
    st.markdown('<div class="zen-subtitle">Data-driven trading strategies for the Stock Exchange of Thailand</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="zen-card">
            <span class="zen-icon">📊</span>
            <h3>Pairs Trading</h3>
            <p>
                • Statistical arbitrage on SET100 pairs<br>
                • Real-time hedge ratio (β) and ADF p-value<br>
                • Live scanner of 100+ pairs<br>
                • Backtest with equity curve & trade log
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="zen-card">
            <span class="zen-icon">📈</span>
            <h3>Time-Series Momentum</h3>
            <p>
                • Moskowitz–Ooi–Pedersen model<br>
                • Volatility scaling & rebalancing<br>
                • Portfolio backtest with performance metrics
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Built with **Streamlit** • Data via **yfinance** • Updated hourly")

else:
    file_path = pages.get(choice)
    if not file_path:
        st.error(f"Page **{choice}** not found in `/pages` folder.")
    else:
        spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        if hasattr(mod, "main"):
            mod.main()
        else:
            st.error(f"Page **{choice}** missing a `main()` function.")

# ============================================================
# FALLBACK WARNING
# ============================================================
if not pages and choice != "Overview":
    st.warning("No pages found in `/pages`. Add files like `01_Pairs_Trading.py` or `02_Momentum_Trading.py`.")
