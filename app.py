import json
import io
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from crew_setup import crew, fetch_prices_task

load_dotenv()

st.set_page_config(
    page_title="Market Research Agent (CrewAI + Gemini)",
    layout="wide",
)

st.title("📈 Market Research Agent — CrewAI + Google Gemini + Plotly")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker (e.g., AAPL, TSLA, INFY.NS)", value="AAPL").strip()
    period = st.selectbox(
        "Period",
        options=["5d", "1mo", "3mo", "6mo", "1y", "2y"],
        index=1,
        help="Longer periods = more data points",
    )
    interval = st.selectbox(
        "Interval",
        options=["1d", "1wk", "1mo"],
        index=0,
        help="Keep 1d for stable JSON token usage",
    )

    run_btn = st.button("Run Market Analysis", type="primary")

col_chart, col_insights = st.columns([2, 1], gap="large")


def _strip_code_fences(s: str) -> str:
    """Clean up fenced code blocks like ```json ... ``` from LLM output."""
    s = s.strip()
    if s.startswith("```"):
        s = s[3:]
        if s.lower().startswith("json"):
            s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


if run_btn:
    with st.spinner("Fetching data & running CrewAI analysis..."):
        # 1) Fetch prices directly for plotting
        csv_data = fetch_prices_task(ticker=ticker, period=period, interval=interval)
        if csv_data.startswith("ERROR"):
            st.error(csv_data)
            st.stop()

        df = pd.read_csv(io.StringIO(csv_data))
        df["Date"] = pd.to_datetime(df["Date"])

        # 🔑 Ensure numeric types
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 2) Plotly charts
        with col_chart:
            st.subheader(f"{ticker} — Price Trend ({period}, {interval})")
            fig = px.line(df, x="Date", y="Close", title=f"{ticker} Close Price")
            st.plotly_chart(fig, use_container_width=True)

            df_sorted = df.sort_values("Date").copy()
            df_sorted["SMA20"] = df_sorted["Close"].rolling(20).mean()
            df_sorted["SMA50"] = df_sorted["Close"].rolling(50).mean()

            fig_ma = px.line(
                df_sorted,
                x="Date",
                y=["Close", "SMA20", "SMA50"],
                title=f"{ticker} Close + SMA20/SMA50",
            )
            st.plotly_chart(fig_ma, use_container_width=True)

        # 3) CrewAI end-to-end (fetch + analyze)
        result = crew.kickoff(inputs={
            "ticker": ticker,
            "period": period,
            "interval": interval,
        })

        # 4) Parse LLM JSON safely
        insights = None
        try:
            if isinstance(result, str):
                cleaned = _strip_code_fences(result)
                insights = json.loads(cleaned)
            elif isinstance(result, dict):
                insights = result
        except Exception as e:
            st.warning(f"Could not parse JSON insights: {e}")

        with col_insights:
            st.subheader("Insights (Gemini Pro)")
            if not insights:
                st.info("No structured insights returned. Check the model key or try a shorter period.")
            else:
                st.metric("Trend", insights.get("trend_direction", "-"))
                st.metric("% Change (total)", f"{insights.get('pct_change_total', 0)}%")
                st.metric("Volatility (ann.)", f"{insights.get('volatility_annualized', 0)}%")
                st.write("**SMA20**:", insights.get("sma20"))
                st.write("**SMA50**:", insights.get("sma50"))
                st.write("**Support**:", insights.get("support"))
                st.write("**Resistance**:", insights.get("resistance"))
                st.write("**Narrative**:")
                st.write(insights.get("narrative", ""))

        st.success("Done ✔")

else:
    st.caption("Enter a ticker and click *Run Market Analysis*.")

st.divider()
st.caption(
    "Data via yfinance (delayed). For education/demos only — not investment advice."
)
