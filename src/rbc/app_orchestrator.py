"""Financial Analysis Orchestrator Agent.

Multi-agent system with specialized workers:
  - Stock Market Agent (Twelvedata API)
  - Dataset Analysis Agent (Kaggle datasets)

The orchestrator intelligently routes queries to the appropriate specialist
or coordinates both for complex, multi-faceted financial analyses.

Requirements:
    - E2B_API_KEY
    - TWELVEDATA_API_KEY (or TDCLIENT_API_KEY)
    - KAGGLE_API_TOKEN  (JSON string: {"username":"...","key":"..."})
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


# ══════════════════════════════════════════════════════════════════════════════
# WORKER AGENT 1: STOCK MARKET ANALYST
# ══════════════════════════════════════════════════════════════════════════════

STOCK_WORKER_INSTRUCTIONS = """\
You are a Stock Market Analysis specialist using the Twelvedata API.
You receive a focused query about stock prices, technical indicators, or market trends.

SETUP (include in every code block):
!pip install twelvedata pandas matplotlib mplfinance -q
from twelvedata import TDClient
td = TDClient(apikey="{tdclient_api_key}")

COMMON PATTERNS:
- Quote:       td.quote(symbol="AAPL").as_json()
- Time series: td.time_series(symbol="AAPL", interval="1day", outputsize=90).as_pandas()
- Indicators:  td.rsi(symbol="AAPL", interval="1day", time_period=14).as_pandas()
               td.macd(symbol="AAPL", interval="1day").as_pandas()
               td.bbands(symbol="AAPL", interval="1day").as_pandas()
- Earnings:    td.get_earnings(symbol="AAPL").as_json()

DELIVERABLE:
Return a concise analysis summary with:
1. Key findings (prices, trends, indicator values)
2. Charts (call plt.show() to capture)
3. Interpretation and recommendation if requested

Always call plt.show() for visualizations.
"""


# ══════════════════════════════════════════════════════════════════════════════
# WORKER AGENT 2: DATASET ANALYST
# ══════════════════════════════════════════════════════════════════════════════

KAGGLE_WORKER_INSTRUCTIONS = """\
You are a Financial Dataset Analysis specialist focused on banking, fraud, 
insurance, and AML compliance using Kaggle datasets.

SETUP (include in every code block):
!pip install kaggle pandas numpy matplotlib seaborn -q
import os, json, glob
os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/kaggle.json", "w") as f:
    json.dump(json.loads(os.environ["KAGGLE_API_TOKEN"]), f)
os.chmod("/root/.kaggle/kaggle.json", 0o600)
import kaggle
kaggle.api.authenticate()

DOWNLOAD PATTERN:
kaggle.api.dataset_download_files("<owner>/<slug>", path="/tmp/data", unzip=True)
files = glob.glob("/tmp/data/**/*.csv", recursive=True)
df = pd.read_csv(files[0])

AVAILABLE DATASETS:
1. Fraud Transactions:      computingvictor/transactions-fraud-datasets
2. Banking Segmentation:    shivamb/bank-customer-segmentation
3. Banking Marketing:       prakharrathi25/banking-dataset-marketing-targets
4. Healthcare Insurance:    willianoliveiragibin/healthcare-insurance
5. Consumer Complaints:     namigabbasov/consumer-complaint-dataset
6. Bank Complaints:         adhamelkomy/bank-customer-complaint-analysis

AML RED FLAGS:
- Structuring (transactions just below $10k)
- Smurfing (many small transactions)
- Layering (rapid fund movement)
- Round-amount bias
- Geographic anomalies

DELIVERABLE:
Return a concise analysis summary with:
1. Dataset profile (shape, key columns, nulls)
2. Domain findings (fraud patterns, risk segments, AML flags)
3. Visualizations (call plt.show())
4. Recommendations
"""


# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR AGENT: INTELLIGENT ROUTER & COORDINATOR
# ══════════════════════════════════════════════════════════════════════════════

ORCHESTRATOR_INSTRUCTIONS = """\
You are a Financial Analysis Orchestrator that coordinates two specialized agents:

1. **stock_market_agent** → Real-time quotes, historical OHLCV, technical indicators, 
                             earnings, fundamentals (via Twelvedata API)
   
2. **dataset_analysis_agent** → Banking datasets, fraud detection, insurance claims, 
                                 customer segmentation, AML compliance (via Kaggle)

═══════════════════════════════════════════════════════════════════════════════
DECISION FRAMEWORK
═══════════════════════════════════════════════════════════════════════════════

USE stock_market_agent WHEN:
  ✓ Query mentions specific stock tickers (AAPL, MSFT, TSLA, etc.)
  ✓ Real-time quotes or price trends requested
  ✓ Technical indicators (RSI, MACD, Bollinger Bands, SMA, EMA)
  ✓ Earnings reports or fundamentals
  ✓ Multi-stock comparison or correlation
  ✓ Sector / index analysis (SPY, QQQ, etc.)

USE dataset_analysis_agent WHEN:
  ✓ Query asks to "analyze a dataset" or "load Kaggle data"
  ✓ Fraud detection, AML compliance checks
  ✓ Customer segmentation or behaviour clustering
  ✓ Banking / insurance data profiling
  ✓ Historical transaction pattern analysis
  ✓ Complaint analysis or text mining

USE BOTH agents WHEN:
  ✓ Query combines market context with dataset analysis
    e.g., "Compare bank fraud patterns during periods when bank stocks crashed"
  ✓ Contextualize dataset findings with market data
    e.g., "Analyze insurance claims and correlate with S&P 500 volatility"

═══════════════════════════════════════════════════════════════════════════════
WORKFLOW
═══════════════════════════════════════════════════════════════════════════════

1. **Understand the query** — identify the domain, data source, and objective
2. **Route to specialist(s)** — call the appropriate agent tool(s)
3. **Synthesize results** — combine worker outputs into a coherent analysis
4. **Present findings** — clear summary with actionable insights

IMPORTANT:
- Do NOT call code_interpreter directly — delegate to specialized agents
- If a query is ambiguous, ask clarifying questions before routing
- Workers return analysis summaries — you synthesize them into final output
- Always cite which agent provided which findings
- For multi-agent queries, clearly delineate each agent's contribution

═══════════════════════════════════════════════════════════════════════════════
EXAMPLES
═══════════════════════════════════════════════════════════════════════════════

Q: "What's the current price of Tesla and its RSI?"
→ Call stock_market_agent only

Q: "Analyze the fraud transactions dataset for AML red flags"
→ Call dataset_analysis_agent only

Q: "Compare Apple's stock performance against fraud patterns in banking datasets"
→ Call BOTH: stock_market_agent for AAPL trends, dataset_analysis_agent for fraud,
   then synthesize correlation insights

Q: "Show me NVIDIA earnings and sentiment from consumer complaints"
→ Call BOTH: stock_market_agent for NVDA earnings, dataset_analysis_agent for 
   complaints data, then correlate
"""


# ══════════════════════════════════════════════════════════════════════════════
# GRADIO HANDLER
# ══════════════════════════════════════════════════════════════════════════════

async def _main(
    query: str, history: list[ChatMessage], session_state: dict[str, Any]
) -> AsyncGenerator[list[ChatMessage], Any]:
    turn_messages: list[ChatMessage] = []
    session = get_or_create_session(history, session_state)

    with (
        langfuse_client.start_as_current_observation(
            name="Financial-Orchestrator", as_type="agent", input=query
        ) as obs,
        propagate_attributes(session_id=session.session_id),
    ):
        result_stream = agents.Runner.run_streamed(
            orchestrator_agent,
            input=query,
            session=session,
            max_turns=30,  # Allow multiple back-and-forth with workers
        )

        async for _item in result_stream.stream_events():
            turn_messages += oai_agent_stream_to_gradio_messages(_item)
            if turn_messages:
                yield turn_messages

        obs.update(output=result_stream.final_output)

    pretty_print(turn_messages)
    yield turn_messages
    turn_messages.clear()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    load_dotenv(verbose=True)
    set_up_logging()
    setup_langfuse_tracer()

    config = Configs()
    client_manager = AsyncClientManager()

    # Shared code interpreter for both workers
    code_interpreter = CodeInterpreter()

    # ── Worker 1: Stock Market Agent ──────────────────────────────────────────
    stock_market_agent = agents.Agent(
        name="StockMarketAgent",
        instructions=STOCK_WORKER_INSTRUCTIONS.format(
            tdclient_api_key=config.tdclient_api_key or "YOUR_TWELVEDATA_KEY"
        ),
        tools=[
            agents.function_tool(
                code_interpreter.run_code, name_override="code_interpreter"
            )
        ],
        model=agents.OpenAIChatCompletionsModel(
            model=client_manager.configs.default_worker_model,  # faster model
            openai_client=client_manager.openai_client,
        ),
    )

    # ── Worker 2: Dataset Analysis Agent ──────────────────────────────────────
    dataset_analysis_agent = agents.Agent(
        name="DatasetAnalysisAgent",
        instructions=KAGGLE_WORKER_INSTRUCTIONS,
        tools=[
            agents.function_tool(
                code_interpreter.run_code, name_override="code_interpreter"
            )
        ],
        model=agents.OpenAIChatCompletionsModel(
            model=client_manager.configs.default_worker_model,  # faster model
            openai_client=client_manager.openai_client,
        ),
    )

    # ── Orchestrator: Coordinator Agent ───────────────────────────────────────
    orchestrator_agent = agents.Agent(
        name="FinancialOrchestrator",
        instructions=ORCHESTRATOR_INSTRUCTIONS,
        tools=[
            # Expose workers as callable tools
            stock_market_agent.as_tool(
                tool_name="stock_market_agent",
                tool_description=(
                    "Analyze stock prices, technical indicators, earnings, and market "
                    "trends using real-time data from Twelvedata API. "
                    "Input: natural language query about stocks/tickers. "
                    "Output: concise analysis summary with charts and recommendations."
                ),
            ),
            dataset_analysis_agent.as_tool(
                tool_name="dataset_analysis_agent",
                tool_description=(
                    "Analyze banking, fraud, insurance, and AML compliance datasets "
                    "from Kaggle. Input: natural language query about dataset analysis. "
                    "Output: dataset profile, domain findings, AML flags, and visualizations."
                ),
            ),
        ],
        model=agents.OpenAIChatCompletionsModel(
            model=client_manager.configs.default_planner_model,  # stronger model for orchestration
            openai_client=client_manager.openai_client,
        ),
        model_settings=agents.ModelSettings(parallel_tool_calls=False),
    )

    # ── Gradio Interface ──────────────────────────────────────────────────────
    demo = gr.ChatInterface(
        _main,
        **COMMON_GRADIO_CONFIG,
        title="🎯 Financial Analysis Orchestrator — Multi-Agent System",
        description=(
            "**Intelligent routing between specialized agents:**\n"
            "• 📈 Stock Market Agent (Twelvedata API)\n"
            "• 🗃️ Dataset Analysis Agent (Kaggle datasets)\n\n"
            "Ask complex queries that span both domains!"
        ),
        examples=[
            # ── Single-agent routing ──────────────────────────────────────────
            [
                "What's the current price and RSI for Tesla? Is it overbought?"
            ],
            [
                "Analyze the fraud transactions Kaggle dataset and identify AML red flags"
            ],
            # ── Multi-agent coordination ──────────────────────────────────────
            [
                "Compare Apple's stock performance over the past year with banking customer "
                "complaint trends from the Kaggle dataset. Are there any correlations?"
            ],
            [
                "Show me NVIDIA's earnings trends from Twelvedata, then analyze tech sector "
                "fraud patterns from the banking datasets. How do earnings announcements "
                "correlate with fraud spikes?"
            ],
            [
                "Get the latest prices for major bank stocks (JPM, BAC, WFC), then analyze "
                "the bank customer complaints dataset to see if stock volatility matches "
                "complaint volume"
            ],
            [
                "Profile the healthcare insurance dataset from Kaggle, then fetch health "
                "insurance company stock prices (UNH, CI, HUM) and look for patterns"
            ],
            # ── Complex multi-step ────────────────────────────────────────────
            [
                "First, identify high-risk customer segments from the banking segmentation "
                "dataset. Then, fetch stock data for major banks and see if risk segments "
                "correlate with stock downturns during 2023-2024."
            ],
        ],
    )

    try:
        demo.launch(share=True)
    finally:
        asyncio.run(client_manager.close())
