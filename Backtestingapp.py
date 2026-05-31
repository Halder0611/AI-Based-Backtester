import streamlit as st
from groq import Groq
from openai import OpenAI
from dotenv import load_dotenv
import yfinance as yf
import ta
import os
import traceback
import numpy as np
import pandas as pd
from datetime import datetime

# SET UP
load_dotenv()

# Groq for formatting user input
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# HuggingFace for code generation
hf_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
)

FORMATTER_MODEL = "llama-3.3-70b-versatile"
CODER_MODEL     = "Qwen/Qwen3-Coder-Next:novita"

# everything the AI generated code is allowed to use
EXEC_SCOPE = {
    "__builtins__": __builtins__,
    "ta":       ta,
    "np":       np,
    "pd":       pd,
    "datetime": datetime,
}



# GROQ LLM — for formatting user input into a precise strategy
def format_strategy(user_input: str) -> str:
    response = groq_client.chat.completions.create(
        model=FORMATTER_MODEL,
        messages=[{
            "role": "user",
            "content": f"""
You are a trading strategy formatter.
A user has described a trading strategy in plain English.
Rewrite it as a clean, precise, structured instruction that a Python developer can code from.

Rules:
- Convert vague terms to exact technical names:
  "average of last 20 days"      -> "20-period SMA"
  "when it looks oversold"       -> "RSI below 30"
  "outer bands"                  -> "Bollinger Bands"
  "short term crosses long term" -> "SMA20 crosses above SMA50"
  "momentum"                     -> "MACD"
- Always specify exact numbers where mentioned
- Use this exact format, only include lines that are relevant:

Instrument: [stock ticker symbol only e.g. AAPL]
Capital: [number only e.g. 10000]
Timeframe: [1m or 5m or 1h or 1d]
Indicators: [comma separated list e.g. SMA20, SMA50, RSI]
Buy when: [exact precise condition]
Sell when: [exact precise condition]
Stop loss: [number]%
Take profit: [number]%

User input: "{user_input}"

Return only the formatted strategy text. Nothing else. No explanation.
"""
        }],
        temperature=0
    )
    return response.choices[0].message.content.strip()


 #HuggingFace Qwen3 Coder writes the backtest function

def generate_backtest_code(formatted_strategy: str) -> str:
    response = hf_client.chat.completions.create(
        model=CODER_MODEL,
        messages=[{
            "role": "user",
            "content": f"""
You are an expert Python quantitative developer.
Write a complete backtesting function based on this trading strategy:

{formatted_strategy}

STRICT Requirements:

1. FUNCTION NAME must be exactly: run_backtest(df)

2. INPUT: df is a pandas DataFrame with columns: Open, High, Low, Close, Volume

3. Always start the function with these exact lines:
   df = df.copy()
   df.columns = df.columns.get_level_values(0)
   df.dropna(inplace=True)
   df = df.reset_index(drop=True)

4. ALLOWED LIBRARIES — use ONLY these, do not import anything else:
   - ta        — for all technical indicators
   - numpy     — already available as np
   - pandas    — already available as pd
   - datetime  — already available as datetime
   These are already imported. Do NOT write any import statements.

5. INDICATORS — use ONLY these ta patterns:
   SMA:          ta.trend.sma_indicator(df['Close'], window=20)
   EMA:          ta.trend.ema_indicator(df['Close'], window=20)
   RSI:          ta.momentum.rsi(df['Close'], window=14)
   MACD line:    ta.trend.macd(df['Close'])
   MACD signal:  ta.trend.macd_signal(df['Close'])
   MACD diff:    ta.trend.macd_diff(df['Close'])
   BB upper:     ta.volatility.bollinger_hband(df['Close'], window=20)
   BB lower:     ta.volatility.bollinger_lband(df['Close'], window=20)
   BB middle:    ta.volatility.bollinger_mavg(df['Close'], window=20)
   ATR:          ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
   Stochastic:   ta.momentum.stoch(df['High'], df['Low'], df['Close'])

6. Add all indicators as new columns on df before the trading loop.
   Call dropna() again after adding indicators.

7. TRADE LOGIC — use Open and Close prices only. No High/Low for entries or exits.
   Loop through rows one by one.
   For each new row when already in a trade:
     - Check Open price first:
         if Open <= stop_loss_price  -> exit at Open price
         if Open >= take_profit_price -> exit at Open price
     - If not exited at Open, check Close:
         if Close meets exit condition -> exit at Close price
   For entry:
     - Check Close price for entry condition
     - Enter trade at next day's Open price

8. METRICS to calculate:
   - total_return  = sum of all return_pct values
   - win_rate      = (trades where return_pct > 0 / total_trades) * 100
   - max_drawdown  = maximum peak to trough % drop in cumulative returns
   - total_trades  = total number of completed trades

9. RETURN this exact dict:
   {{
       "total_return":  float,
       "win_rate":      float,
       "max_drawdown":  float,
       "total_trades":  int,
       "trades": [
           {{
               "entry_date":  string,
               "exit_date":   string,
               "entry_price": float,
               "exit_price":  float,
               "return_pct":  float
           }}
       ]
   }}

10. Return ONLY raw Python code.
    No import statements. No markdown. No backticks. No explanation. No print statements.
    The code must run correctly when passed to exec().
"""
        }],
        temperature=0
    )

    code = response.choices[0].message.content.strip()

    # strip markdown backticks if model adds them anyway
    if code.startswith("```"):
        lines = code.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)

    return code.strip()



def get_data(ticker: str, period: str = "2y", interval: str = "1d"):
    data = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True
    )
    if data.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol.")
    return data



def run_generated_code(code: str, data):
    local_scope = {}

    try:
        exec(code, EXEC_SCOPE, local_scope)
    except Exception as e:
        raise ValueError(f"Generated code has a syntax error: {e}")

    if "run_backtest" not in local_scope:
        raise ValueError("No run_backtest() function found in generated code. Try again.")

    results = local_scope["run_backtest"](data)

    # all keys exist
    for key in ["total_return", "win_rate", "max_drawdown", "total_trades"]:
        if key not in results:
            results[key] = 0
    if "trades" not in results:
        results["trades"] = []

    return results



def extract_ticker(formatted: str) -> str:
    for line in formatted.split("\n"):
        if line.strip().lower().startswith("instrument:"):
            ticker = line.split(":", 1)[1].strip().split()[0].upper()
            return ticker
    return "AAPL"

def extract_timeframe(formatted: str) -> str:
    valid = ["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]
    for line in formatted.split("\n"):
        if line.strip().lower().startswith("timeframe:"):
            tf = line.split(":", 1)[1].strip().split()[0]
            if tf in valid:
                return tf
    return "1d"



# STREAMLIT UI COMPLETELY CREATED BY CALUDE 
st.set_page_config(
    page_title="AI Backtester",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Backtester")
st.caption("Describe your trading strategy in plain English. AI formats it, writes the code, and runs it on real market data.")
st.divider()

user_input = st.text_area(
    label="Your Strategy",
    placeholder="e.g. Buy AAPL when the 20 day average crosses above the 50 day average. Sell when it crosses back down. 10000 capital, daily timeframe, 2% stop loss, 6% take profit.",
    height=140
)

col1, col2 = st.columns([1, 1])
with col1:
    period = st.selectbox(
        "Historical data range",
        options=["6mo", "1y", "2y", "5y"],
        index=2
    )
with col2:
    st.write("")
    st.write("")
    run_button = st.button("🚀 Run Backtest", type="primary", use_container_width=True)

st.divider()

# ------------------------------------------------
# PIPELINE
# ------------------------------------------------
if run_button:
    if not user_input.strip():
        st.warning("Please enter a strategy first.")
        st.stop()

    # STEP 1
    with st.spinner("Step 1 / 3 — Formatting your strategy..."):
        try:
            formatted = format_strategy(user_input)
        except Exception as e:
            st.error(f"Formatting failed: {e}")
            st.stop()

    st.subheader("📋 Formatted Strategy")
    st.code(formatted, language="text")

    # STEP 2
    with st.spinner("Step 2 / 3 — Qwen3 Coder is writing the backtest..."):
        try:
            code = generate_backtest_code(formatted)
        except Exception as e:
            st.error(f"Code generation failed: {e}")
            st.stop()

    with st.expander("🧠 View Generated Backtest Code"):
        st.code(code, language="python")

    # STEP 3
    ticker    = extract_ticker(formatted)
    timeframe = extract_timeframe(formatted)

    with st.spinner(f"Step 3 / 3 — Downloading {ticker} data and running backtest..."):
        try:
            data    = get_data(ticker, period=period, interval=timeframe)
            results = run_generated_code(code, data)
        except ValueError as e:
            st.error(str(e))
            with st.expander("🔍 View generated code for debugging"):
                st.code(code, language="python")
            st.info("💡 Try clicking Run Backtest again — the AI sometimes fixes itself on retry.")
            st.stop()
        except Exception as e:
            st.error(f"Backtest failed: {e}")
            with st.expander("🔍 Full error details"):
                st.code(traceback.format_exc())
            st.info("💡 Try clicking Run Backtest again.")
            st.stop()

    # RESULTS
    st.subheader(f"📊 Results — {ticker}")

    total_return = round(results.get("total_return", 0), 2)
    win_rate     = round(results.get("win_rate", 0), 2)
    max_dd       = round(results.get("max_drawdown", 0), 2)
    total_trades = results.get("total_trades", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Return",  f"{total_return}%", delta=f"{total_return}%")
    c2.metric("Win Rate",      f"{win_rate}%")
    c3.metric("Max Drawdown",  f"{max_dd}%",        delta=f"{max_dd}%", delta_color="inverse")
    c4.metric("Total Trades",  total_trades)

    trades = results.get("trades", [])
    if trades:
        st.subheader("🗒️ Trade History")
        st.dataframe(trades, use_container_width=True)
    else:
        st.info("No trades were executed. Try a longer data range or adjust your strategy.")
