import os
import io
import yfinance as yf
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# ---- LLM (Google Gemini Pro via LangChain) ----
# Options: "gemini-1.5-pro" (quality) or "gemini-1.5-flash" (faster)
llm = ChatGoogleGenerativeAI(
    model="google/gemini-1.5-pro",
    temperature=0.2,
    convert_system_message_to_human=True,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

def fetch_prices_task(ticker: str, period: str = "1mo", interval: str = "1d") -> str:
    """Fetch OHLCV with yfinance and return CSV (Date, Open, High, Low, Close, Volume)."""
    if not ticker:
        return "ERROR: Missing ticker"
    try:
        df = yf.download(
            ticker.strip(),
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as e:
        return f"ERROR: {e}"
    if df is None or df.empty:
        return "ERROR: No data returned. Try a different period/interval."
    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    out = df[[date_col, "Open", "High", "Low", "Close", "Volume"]].rename(columns={date_col: "Date"})
    out = out.tail(300)  # limit rows
    return out.to_csv(index=False)

# ---- Agents ----
market_data_agent = Agent(
    role="Market Data Fetcher",
    goal=(
        "Retrieve reliable, recent OHLCV price data for a requested stock ticker and "
        "provide it as compact CSV."
    ),
    backstory=(
        "You specialize in gathering clean, ready-to-analyze market time series data."
    ),
    allow_delegation=False,
    llm=llm,
)

analyst_agent = Agent(
    role="Quantitative Analyst",
    goal=(
        "Analyze the provided OHLCV series and return objective insights and risks in strict JSON."
    ),
    backstory=(
        "You think like a quantitative analyst. You compute trends, moving averages, daily returns, "
        "volatility, and support/resistance zones using only the provided data."
    ),
    allow_delegation=False,
    llm=llm,
)

# ---- Tasks ----
fetch_task = Task(
    description=(
        "Fetch recent OHLCV for the stock ticker. Use period={period} and interval={interval}. "
        "Return a compact CSV with columns: Date, Open, High, Low, Close, Volume."
    ),
    expected_output=(
        "CSV string with Date,Open,High,Low,Close,Volume. If failing, return 'ERROR: ...'"
    ),
    agent=market_data_agent,
    func=fetch_prices_task,
)

analyze_task = Task(
    description=(
        "You are given market data as CSV in the context. Parse it and compute:\n"
        "1) trend_direction: up/down/sideways (based on slope of Close)\n"
        "2) pct_change_total: percentage change from first Close to last Close\n"
        "3) volatility_annualized: estimate using daily returns std * sqrt(252)\n"
        "4) moving_averages: last values of SMA20 and SMA50\n"
        "5) key_levels: rough support and resistance (two numbers each)\n"
        "6) narrative: a brief, neutral summary (<=80 words)\n\n"
        "Output STRICT JSON with keys: {trend_direction, pct_change_total, volatility_annualized, "
        "sma20, sma50, support, resistance, narrative}. No markdown, no extra text."
    ),
    expected_output=(
        "A single JSON object only. Example: {\"trend_direction\":\"up\", ...}"
    ),
    agent=analyst_agent,
    context=[fetch_task],
)

# ---- Crew ----
crew = Crew(
    agents=[market_data_agent, analyst_agent],
    tasks=[fetch_task, analyze_task],
    process=Process.sequential,
)