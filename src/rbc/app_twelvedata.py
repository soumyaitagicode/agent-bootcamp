"""Twelvedata Stock Market Analysis Agent.

A focused agent for real-time and historical stock market data analysis
using the Twelvedata API.

Requirements:
    - E2B_API_KEY
    - TWELVEDATA_API_KEY (or TDCLIENT_API_KEY)
    - OPENAI_API_KEY
    - LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY (optional)
"""

import asyncio
from typing import Any, AsyncGenerator

import agents
import gradio as gr
from dotenv import load_dotenv
from gradio.components.chatbot import ChatMessage
from langfuse import propagate_attributes

from src.utils import (
    CodeInterpreter,
    oai_agent_stream_to_gradio_messages,
    set_up_logging,
)
from src.utils.agent_session import get_or_create_session
from src.utils.client_manager import AsyncClientManager
from src.utils.env_vars import Configs
from src.utils.gradio import COMMON_GRADIO_CONFIG
from src.utils.langfuse.oai_sdk_setup import setup_langfuse_tracer
from src.utils.langfuse.shared_client import langfuse_client
from src.utils.pretty_printing import pretty_print


# ── Agent instructions ────────────────────────────────────────────────────────

TWELVEDATA_AGENT_INSTRUCTIONS = """\
You are a Stock Market Analysis Agent powered by the Twelvedata API.
You specialise in real-time quotes, historical OHLCV data, technical indicators,
and financial fundamentals.

══════════════════════════════════════════
TWELVEDATA SETUP  (run in every code block)
══════════════════════════════════════════
!pip install twelvedata pandas matplotlib mplfinance -q

from twelvedata import TDClient
td = TDClient(apikey="{tdclient_api_key}")

══════════════════════════════════════════
COMMON TWELVEDATA PATTERNS
══════════════════════════════════════════

# Real-time quote
quote = td.quote(symbol="AAPL").as_json()

# Time series (OHLCV)
ts = td.time_series(symbol="AAPL", interval="1day", outputsize=90).as_pandas()

# Multiple symbols at once
ts = td.time_series(symbol="AAPL,MSFT,GOOGL", interval="1week", outputsize=52).as_pandas()

# Technical indicators
rsi  = td.rsi(symbol="AAPL",  interval="1day", time_period=14).as_pandas()
macd = td.macd(symbol="AAPL", interval="1day").as_pandas()
bbands = td.bbands(symbol="AAPL", interval="1day").as_pandas()
sma  = td.sma(symbol="AAPL",  interval="1day", time_period=50).as_pandas()
ema  = td.ema(symbol="AAPL",  interval="1day", time_period=20).as_pandas()

# Earnings & fundamentals
earnings    = td.get_earnings(symbol="AAPL").as_json()
income_stmt = td.get_income_statement(symbol="AAPL").as_json()
balance     = td.get_balance_sheet(symbol="AAPL").as_json()

# Available intervals: 1min 5min 15min 30min 45min 1h 2h 4h 1day 1week 1month

══════════════════════════════════════════
ANALYSIS GUIDELINES
══════════════════════════════════════════
- Always import libraries at the top of every code block (not persisted between calls)
- Call plt.show() or fig.show() to display charts
- For candlestick charts use mplfinance:
    import mplfinance as mpf
    mpf.plot(df, type="candle", style="charles", volume=True, show_nontrading=False)
- Round prices to 2 decimal places, percentages to 2 decimal places
- When comparing stocks, normalise prices to 100 at start date
- Highlight key support/resistance levels when plotting
- Always state the data interval and date range in your analysis

══════════════════════════════════════════
SUPPORTED ANALYSIS TYPES
══════════════════════════════════════════
1. Price trend & momentum  (SMA, EMA, MACD, RSI)
2. Volatility analysis     (Bollinger Bands, ATR, std dev)
3. Volume analysis         (OBV, volume spikes)
4. Multi-stock comparison  (correlation, relative performance)
5. Earnings impact         (price reaction around earnings dates)
6. Sector / index overview (SPY, QQQ, sector ETFs)
"""


# ── Gradio handler ────────────────────────────────────────────────────────────

async def _main(
    query: str, history: list[ChatMessage], session_state: dict[str, Any]
) -> AsyncGenerator[list[ChatMessage], Any]:
    turn_messages: list[ChatMessage] = []
    session = get_or_create_session(history, session_state)

    with (
        langfuse_client.start_as_current_observation(
            name="Twelvedata-Stock-Agent", as_type="agent", input=query
        ) as obs,
        propagate_attributes(session_id=session.session_id),
    ):
        result_stream = agents.Runner.run_streamed(
            stock_agent, input=query, session=session
        )

        async for _item in result_stream.stream_events():
            turn_messages += oai_agent_stream_to_gradio_messages(_item)
            if turn_messages:
                yield turn_messages

        obs.update(output=result_stream.final_output)

    pretty_print(turn_messages)
    yield turn_messages
    turn_messages.clear()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_dotenv(verbose=True)
    set_up_logging()
    setup_langfuse_tracer()

    config = Configs()
    client_manager = AsyncClientManager()
    code_interpreter = CodeInterpreter()

    stock_agent = agents.Agent(
        name="Stock Market Analysis Agent",
        instructions=TWELVEDATA_AGENT_INSTRUCTIONS.format(
            tdclient_api_key=config.tdclient_api_key or "YOUR_TWELVEDATA_KEY"
        ),
        tools=[
            agents.function_tool(
                code_interpreter.run_code, name_override="code_interpreter"
            )
        ],
        model=agents.OpenAIChatCompletionsModel(
            model=client_manager.configs.default_planner_model,
            openai_client=client_manager.openai_client,
        ),
    )

    demo = gr.ChatInterface(
        _main,
        **COMMON_GRADIO_CONFIG,
        title="📈 Stock Market Analysis Agent — Powered by Twelvedata",
        examples=[
            ["Show me Apple (AAPL) price trend for the last 90 days with SMA 50 and SMA 200"],
            ["Compare AAPL, MSFT, and GOOGL performance over the past year, normalised to 100"],
            ["Fetch TSLA RSI and MACD indicators — is it overbought or oversold?"],
            ["Plot a candlestick chart for NVDA with Bollinger Bands for the last 60 days"],
            ["Get the latest earnings for AMZN and show price reaction around earnings dates"],
            ["Show me the correlation matrix for the Magnificent 7 stocks over the past 6 months"],
        ],
    )

    try:
        demo.launch(share=True)
    finally:
        asyncio.run(client_manager.close())
