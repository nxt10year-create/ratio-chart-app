import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Ratio Chart + RSI", layout="wide")
st.title("📈 Sector / Index Ratio Chart with RSI")

# ----------------------------------------------------------------------
# Yahoo Finance symbols (agar koi symbol data na de to yahan edit kar lena)
# ----------------------------------------------------------------------
NUMERATORS = {
    "Nifty Bank": "^NSEBANK",
    "Nifty PSU Bank": "^CNXPSUBANK",
    "Nifty Private Bank": "NIFTY_PVT_BANK.NS",
    "Nifty Financial Services": "^CNXFIN",
    "Nifty IT": "^CNXIT",
    "Nifty Auto": "^CNXAUTO",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty Healthcare Index": "NIFTY_HEALTHCARE.NS",
    "Nifty FMCG": "^CNXFMCG",
    "Nifty Consumer Durables": "NIFTY_CONSR_DURBL.NS",
    "Nifty Metal": "^CNXMETAL",
    "Nifty Energy": "^CNXENERGY",
    "Nifty Oil & Gas": "NIFTY_OIL_AND_GAS.NS",
    "Nifty Realty": "^CNXREALTY",
    "Nifty Media": "^CNXMEDIA",
    "Nifty 50": "^NSEI",
    "Nifty Next 50": "^NSMIDCP",
    "Nifty 200": "^CNX200",
    "Nifty Midcap 150": "NIFTYMIDCAP150.NS",
}

DENOMINATORS = {
    "Nifty 50": "^NSEI",
    "Gold": "GC=F",      # USD
    "Silver": "SI=F",    # USD
    "US Oil": "CL=F",    # USD (WTI Crude)
}

USDINR = "INR=X"


# ----------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_close(symbol: str, start: str) -> pd.Series:
    try:
        df = yf.download(symbol, start=start, auto_adjust=False, progress=False)
    except Exception:
        return pd.Series(dtype=float)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.name = symbol
    return s


def rsi_wilder(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def resample_series(s: pd.Series, tf: str) -> pd.Series:
    if tf == "Daily":
        return s
    rule = "W-FRI" if tf == "Weekly" else "ME"
    return s.resample(rule).last().dropna()


def build_ratio(num_sym, den_sym, den_is_usd, start):
    num = load_close(num_sym, start)
    den = load_close(den_sym, start)
    if num.empty or den.empty:
        return None, "Data nahi mila"

    if den_is_usd:
        fx = load_close(USDINR, start)
        if fx.empty:
            return None, "USDINR data nahi mila"
        df = pd.concat([num, fx, den], axis=1, keys=["num", "fx", "den"])
        df = df.ffill().dropna()
        df["num_usd"] = df["num"] / df["fx"]          # INR -> USD
        df["ratio"] = df["num_usd"] / df["den"]
    else:
        df = pd.concat([num, den], axis=1, keys=["num", "den"]).ffill().dropna()
        df["ratio"] = df["num"] / df["den"]
    return df["ratio"], None


# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    den_name = st.selectbox("Denominator", list(DENOMINATORS.keys()), index=0)

    select_all = st.checkbox("Select all numerators", value=True)
    num_names = st.multiselect(
        "Numerator sectors/indices",
        list(NUMERATORS.keys()),
        default=list(NUMERATORS.keys()) if select_all else [],
    )

    skip_identical = st.checkbox("Skip identical pairs (e.g. Nifty 50 / Nifty 50)", value=True)

    timeframe = st.selectbox("Timeframe", ["Daily", "Weekly", "Monthly"], index=0)
    years = st.slider("History (years)", 1, 20, 5)
    rsi_len = st.number_input("RSI length", 2, 50, 14)
    show_ma = st.checkbox("Show ratio 50-period MA", value=False)
    cols_per_row = st.radio("Charts per row", [1, 2], index=0, horizontal=True)
    enable_png = st.checkbox(
        "PNG download bhi dikhao (pip install kaleido chahiye, thoda slow)", value=False
    )

den_sym = DENOMINATORS[den_name]
den_is_usd = den_name != "Nifty 50"
start = (pd.Timestamp.today() - pd.DateOffset(years=years + 1)).strftime("%Y-%m-%d")

if den_is_usd:
    st.info(
        f"Denominator **{den_name}** USD mein hai, isliye har numerator (INR) ko pehle "
        f"USDINR se USD mein convert kiya gaya hai, phir ratio banaya gaya hai."
    )

# Skip identical pairs
if skip_identical:
    num_names = [n for n in num_names if not (n == den_name)]

if not num_names:
    st.warning("Koi numerator select nahi hai (ya identical pair skip ho gaya).")
    st.stop()


# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
def make_chart(title, ratio, rsi_len, show_ma):
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.7, 0.3], vertical_spacing=0.04,
    )
    fig.add_trace(go.Scatter(x=ratio.index, y=ratio, name="Ratio",
                             line=dict(width=1.6, color="#1f77b4")), row=1, col=1)
    if show_ma:
        ma = ratio.rolling(50).mean()
        fig.add_trace(go.Scatter(x=ma.index, y=ma, name="MA50",
                                 line=dict(width=1, color="orange")), row=1, col=1)

    rsi = rsi_wilder(ratio, rsi_len)
    fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name=f"RSI({rsi_len})",
                             line=dict(width=1.3, color="purple")), row=2, col=1)
    for lvl, clr in [(70, "red"), (50, "gray"), (30, "green")]:
        fig.add_hline(y=lvl, line_dash="dot", line_color=clr, line_width=1, row=2, col=1)

    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_layout(
        title=title, height=560, showlegend=False,
        margin=dict(l=10, r=10, t=45, b=10),
        xaxis2_rangeslider_visible=False,
    )
    return fig


progress = st.progress(0.0, text="Loading data...")
charts = []
errors = []
for i, name in enumerate(num_names):
    ratio, err = build_ratio(NUMERATORS[name], den_sym, den_is_usd, start)
    progress.progress((i + 1) / len(num_names), text=f"Loading {name}...")
    if ratio is None or ratio.empty:
        errors.append(f"{name}: {err or 'empty data'}")
        continue
    ratio = resample_series(ratio, timeframe)
    # RSI warmup ke baad sirf selected years dikhana
    cutoff = pd.Timestamp.today() - pd.DateOffset(years=years)
    fig = make_chart(f"{name} / {den_name}" + (" (USD)" if den_is_usd else ""),
                     ratio, int(rsi_len), show_ma)
    # x-range ko selected years tak limit karo (RSI calc poore data par hua hai)
    fig.update_xaxes(range=[cutoff, ratio.index[-1]])
    charts.append((name, fig, ratio))
progress.empty()

if errors:
    with st.expander(f"⚠️ {len(errors)} symbol(s) ka data nahi mila"):
        for e in errors:
            st.write("•", e)
        st.caption("Upar NUMERATORS dict mein Yahoo symbol check/edit kar lijiye.")

def render_chart(container, idx, name, fig, ratio):
    container.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")

    fname = f"{name}_by_{den_name}_{timeframe}"
    for ch in [" ", "&", "/"]:
        fname = fname.replace(ch, "_")

    # CSV: ratio + RSI data
    data = pd.DataFrame({"Ratio": ratio, f"RSI_{int(rsi_len)}": rsi_wilder(ratio, int(rsi_len))})
    data.index.name = "Date"

    b1, b2, b3 = container.columns(3)
    b1.download_button(
        "⬇️ Interactive HTML",
        fig.to_html(include_plotlyjs="cdn"),
        file_name=f"{fname}.html",
        mime="text/html",
        key=f"html_{idx}",
    )
    b2.download_button(
        "⬇️ Data CSV",
        data.to_csv().encode("utf-8"),
        file_name=f"{fname}.csv",
        mime="text/csv",
        key=f"csv_{idx}",
    )
    if enable_png:
        try:
            png = fig.to_image(format="png", width=1400, height=800, scale=2)
            b3.download_button(
                "⬇️ PNG image",
                png,
                file_name=f"{fname}.png",
                mime="image/png",
                key=f"png_{idx}",
            )
        except Exception:
            b3.caption("PNG ke liye `pip install kaleido` karein")


for i in range(0, len(charts), cols_per_row):
    cols = st.columns(cols_per_row)
    for j, c in enumerate(cols):
        if i + j < len(charts):
            name, fig, ratio = charts[i + j]
            render_chart(c, i + j, name, fig, ratio)
