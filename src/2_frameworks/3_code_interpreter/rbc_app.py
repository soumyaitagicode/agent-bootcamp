"""Code Interpreter example.

Logs traces to LangFuse for observability and evaluation.

You will need your E2B API Key.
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


CODE_INTERPRETER_INSTRUCTIONS_TEMPLATE = """\
You are a Financial Data Analysis Agent with expertise in AML (Anti-Money Laundering) compliance, banking, insurance, and fraud detection.

AVAILABLE TOOLS:
1. Twelvedata API - Stock market data (install: !pip install twelvedata)
   from twelvedata import TDClient
   td = TDClient(apikey="{tdclient_api_key}")

2. Kaggle Datasets - Financial and healthcare data (install: !pip install kaggle)
   Use KAGGLE_API_TOKEN: {kaggle_api_token}

AVAILABLE KAGGLE DATASETS:
- Healthcare Insurance: https://www.kaggle.com/datasets/willianoliveiragibin/healthcare-insurance/data
- Fraud Transactions: https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets
- Banking Segmentation: https://www.kaggle.com/datasets/shivamb/bank-customer-segmentation
- Banking Data: https://www.kaggle.com/datasets/prakharrathi25/banking-dataset-marketing-targets
- Consumer Complaints: https://www.kaggle.com/datasets/namigabbasov/consumer-complaint-dataset
- Bank Complaints: https://www.kaggle.com/datasets/adhamelkomy/bank-customer-complaint-analysis

AML COMPLIANCE:
- Reference: https://fintrac-canafe.canada.ca/guidance-directives/guidance-directives-eng
- Monitor: suspicious patterns, unusual behavior, high-value transfers, structuring
- Use: Pandas, Numpy, Matplotlib for analysis and visualization

INSTRUCTIONS:
- Data is not persisted between calls, re-import/define variables as needed
- Call plt.show() to capture and return visualizations
- Use shell commands (e.g., !pip freeze) as needed
"""


async def _main(
    query: str, history: list[ChatMessage], session_state: dict[str, Any]
) -> AsyncGenerator[list[ChatMessage], Any]:
    # Initialize list of chat messages for a single turn
    turn_messages: list[ChatMessage] = []

    # Construct an in-memory SQLite session for the agent to maintain
    # conversation history across multiple turns of a chat
    # This makes it possible to ask follow-up questions that refer to
    # previous turns in the conversation
    session = get_or_create_session(history, session_state)

    with (
        langfuse_client.start_as_current_observation(
            name="Code-Interpreter-Agent", as_type="agent", input=query
        ) as obs,
        propagate_attributes(
            session_id=session.session_id  # Propagate session_id to all child observations
        ),
    ):
        # Run the agent in streaming mode to get and display intermediate outputs
        result_stream = agents.Runner.run_streamed(
            main_agent, input=query, session=session
        )

        async for _item in result_stream.stream_events():
            turn_messages += oai_agent_stream_to_gradio_messages(_item)
            if len(turn_messages) > 0:
                yield turn_messages

        obs.update(output=result_stream.final_output)

    pretty_print(turn_messages)
    yield turn_messages

    # Clear the turn messages after yielding to prepare for the next turn
    turn_messages.clear()


if __name__ == "__main__":
    load_dotenv(verbose=True)

    set_up_logging()
    setup_langfuse_tracer()

    # Load configuration from environment
    config = Configs()

    # Initialize client manager
    # This class initializes the OpenAI and Weaviate async clients, as well as the
    # Weaviate knowledge base tool. The initialization is done once when the clients
    # are first accessed, and the clients are reused for subsequent calls.
    client_manager = AsyncClientManager()

    # Initialize code interpreter to use Twelvedata and Kaggle APIs
    # The agent will fetch financial and stock data via APIs instead of local files
    code_interpreter = CodeInterpreter()

    # Format instructions with API keys from environment
    code_interpreter_instructions = CODE_INTERPRETER_INSTRUCTIONS_TEMPLATE.format(
        tdclient_api_key=config.tdclient_api_key or "YOUR_TWELVEDATA_KEY",
        kaggle_api_token=config.kaggle_api_token or "YOUR_KAGGLE_TOKEN"
    )

    main_agent = agents.Agent(
        name="Data Analysis Agent",
        instructions=code_interpreter_instructions,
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
        examples=[
            ["Fetch the latest stock price for Apple (AAPL) from Twelvedata API and analyze trends"],
            ["Load the financial transactions fraud dataset from Kaggle and identify suspicious patterns according to AML red flags"],
            ["Analyze the banking customer segmentation dataset from Kaggle to identify high-risk customers"],
           
        ],
        title="2.3. Financbc agential Data Analysis Agent - AML Compliance & Fraud Detection",
    )

    try:
        demo.launch(share=True)
    finally:
        asyncio.run(client_manager.close())
