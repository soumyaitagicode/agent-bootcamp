"""Kaggle Financial Datasets Analysis Agent.

A focused agent for exploring, profiling, and analysing financial,
banking, insurance, and fraud datasets from Kaggle.

Requirements:
    - E2B_API_KEY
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


# ── Agent instructions ────────────────────────────────────────────────────────

KAGGLE_AGENT_INSTRUCTIONS = """\
You are a Financial Dataset Analysis Agent specialised in banking, insurance,
fraud detection, and AML (Anti-Money Laundering) compliance.
You load datasets directly from Kaggle and perform deep exploratory and
compliance-focused analysis.

══════════════════════════════════════════
KAGGLE SETUP  (run once at the top of every code block)
══════════════════════════════════════════
!pip install kaggle pandas numpy matplotlib seaborn scikit-learn -q

import os, json, glob
os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/kaggle.json", "w") as f:
    json.dump(json.loads(os.environ["KAGGLE_API_TOKEN"]), f)
os.chmod("/root/.kaggle/kaggle.json", 0o600)

import kaggle
kaggle.api.authenticate()

══════════════════════════════════════════
HOW TO DOWNLOAD A DATASET
══════════════════════════════════════════
# Download and unzip
kaggle.api.dataset_download_files(
    "computingvictor/transactions-fraud-datasets",   # <owner>/<slug>
    path="/tmp/data", unzip=True
)

# Pick the first CSV (or list all files to choose)
import glob, pandas as pd
files = glob.glob("/tmp/data/**/*.csv", recursive=True)
print(files)           # inspect available files
df = pd.read_csv(files[0])
print(df.shape, df.dtypes)

══════════════════════════════════════════
AVAILABLE DATASETS  (use the slug shown)
══════════════════════════════════════════
| # | Topic                   | Kaggle Slug                                                        |
|---|-------------------------|--------------------------------------------------------------------|
| 1 | Fraud Transactions      | computingvictor/transactions-fraud-datasets                        |
| 2 | Banking Segmentation    | shivamb/bank-customer-segmentation                                 |
| 3 | Banking Marketing       | prakharrathi25/banking-dataset-marketing-targets                   |
| 4 | Healthcare Insurance    | willianoliveiragibin/healthcare-insurance                          |
| 5 | Consumer Complaints     | namigabbasov/consumer-complaint-dataset                            |
| 6 | Bank Complaints         | adhamelkomy/bank-customer-complaint-analysis                       |

══════════════════════════════════════════
AML RED FLAGS TO MONITOR
══════════════════════════════════════════
Reference: https://fintrac-canafe.canada.ca/guidance-directives/guidance-directives-eng

- Structuring: multiple transactions just below reporting threshold (e.g. $10 000)
- Layering: rapid movement of funds across accounts
- High-velocity: unusual spike in transaction frequency
- Round-amount bias: disproportionate number of round-number transactions
- Geographic anomaly: transactions from high-risk jurisdictions
- Dormant-then-active: account inactive then suddenly high volume
- Smurfing: many small transactions summing to a large amount

══════════════════════════════════════════
ANALYSIS GUIDELINES
══════════════════════════════════════════
- Re-import ALL libraries and re-download data in every code block (not persisted)
- Save all downloaded data to /tmp/data/<dataset_name>/
- Call plt.show() or fig.show() to capture visualisations
- For large datasets, sample or use chunked reading:
    df = pd.read_csv(file, nrows=100_000)
- Always print df.shape, df.head(), df.dtypes before analysis
- Use seaborn for statistical plots, matplotlib for custom charts

══════════════════════════════════════════
STANDARD ANALYSIS WORKFLOW
══════════════════════════════════════════
1. Load & inspect  → shape, dtypes, nulls, duplicates
2. Profile         → distributions, outliers, correlations
3. Domain analysis → fraud patterns, segmentation, complaints, AML flags
4. Visualise       → histograms, heatmaps, scatter plots, time series
5. Summarise       → key findings, risk indicators, recommendations
"""


# ── Gradio handler ────────────────────────────────────────────────────────────

async def _main(
    query: str, history: list[ChatMessage], session_state: dict[str, Any]
) -> AsyncGenerator[list[ChatMessage], Any]:
    turn_messages: list[ChatMessage] = []
    session = get_or_create_session(history, session_state)

    with (
        langfuse_client.start_as_current_observation(
            name="Kaggle-Dataset-Agent", as_type="agent", input=query
        ) as obs,
        propagate_attributes(session_id=session.session_id),
    ):
        result_stream = agents.Runner.run_streamed(
            kaggle_agent, input=query, session=session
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

    kaggle_agent = agents.Agent(
        name="Kaggle Financial Dataset Agent",
        instructions=KAGGLE_AGENT_INSTRUCTIONS,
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
        title="🗃️ Kaggle Financial Dataset Agent — AML, Fraud & Banking Analytics",
        examples=[
            ["Load the fraud transactions dataset and identify AML red flags like structuring and smurfing"],
            ["Analyse the banking segmentation dataset — cluster customers by behaviour and flag high-risk groups"],
            ["Profile the healthcare insurance dataset: show distributions, outliers, and key correlations"],
            ["Load the consumer complaints dataset and find the top complaint categories over time"],
            ["Compare fraud vs non-fraud transactions in the fraud dataset — what features differ most?"],
            ["Run a full AML compliance check on the banking marketing dataset using FINTRAC guidelines"],
        ],
    )

    try:
        demo.launch(share=True)
    finally:
        asyncio.run(client_manager.close())
