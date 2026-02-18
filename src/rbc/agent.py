"""Data Profile Agent.

Drop-in replacement / extension for the existing Code-Interpreter agent
pattern used in app.py.

Usage (standalone):
    agent = build_data_profile_agent(client_manager, code_interpreter)
    result: DataProfilingOutput = await run_data_profile_agent(
        agent,
        DataProfilingInput(
            dataset_name="fraud_transactions",
            kaggle_dataset_url="https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets",
            compute_correlations=True,
            detect_pii=True,
            next_agent="AMLAnalysisAgent",
        ),
        session_state={},
    )

Usage (as a handoff tool from another agent):
    The agent exposes `profile_dataset` as a callable tool that accepts
    a JSON-serialised ``DataProfilingInput`` and returns a
    JSON-serialised ``DataProfilingOutput``.
"""

from __future__ import annotations

import json
from typing import Any

import agents
from agents import Agent, function_tool

from .models import DataProfilingInput, DataProfilingOutput, ProfileStatus
from .prompts import DATA_PROFILE_SYSTEM_PROMPT, build_profiling_code
from async_utils import gather_with_progress  # re-use existing util


# ---------------------------------------------------------------------------
# Core async function (called by both the agent and the handoff tool)
# ---------------------------------------------------------------------------


async def run_profiling(
    inp: DataProfilingInput,
    code_interpreter: "CodeInterpreter",  # noqa: F821 – imported in callers
) -> DataProfilingOutput:
    """Execute data profiling and parse the output into a typed model."""
    code = build_profiling_code(inp)

    raw_json_str = await code_interpreter.run_code(code)

    # The code_interpreter returns a CodeInterpreterOutput JSON.
    # stdout lines contain the printed JSON payload.
    ci_output = json.loads(raw_json_str)
    stdout_lines: list[str] = ci_output.get("stdout", [])
    error_info = ci_output.get("error")

    if error_info:
        return DataProfilingOutput(
            status=ProfileStatus.FAILED,
            dataset_name=inp.dataset_name,
            next_agent=inp.next_agent,
            error_message=f"{error_info.get('name','Error')}: {error_info.get('value','unknown')}",
        )

    # Find the last line that looks like a JSON object (our output)
    payload_line = next(
        (line for line in reversed(stdout_lines) if line.strip().startswith("{")),
        None,
    )
    if payload_line is None:
        return DataProfilingOutput(
            status=ProfileStatus.FAILED,
            dataset_name=inp.dataset_name,
            next_agent=inp.next_agent,
            error_message="No JSON output found in stdout.",
        )

    try:
        return DataProfilingOutput.model_validate_json(payload_line)
    except Exception as exc:
        return DataProfilingOutput(
            status=ProfileStatus.FAILED,
            dataset_name=inp.dataset_name,
            next_agent=inp.next_agent,
            error_message=f"Output parse error: {exc}",
        )


# ---------------------------------------------------------------------------
# Handoff / callable tool  (for use by orchestrator agents)
# ---------------------------------------------------------------------------


def make_profile_dataset_tool(code_interpreter: "CodeInterpreter"):  # noqa: F821
    """Return an ``agents`` function_tool that profiles a dataset.

    The tool accepts / returns plain JSON strings so it is compatible with
    any agent framework that passes tool arguments as text.
    """

    async def profile_dataset(profiling_input_json: str) -> str:
        """Profile a dataset and return a JSON-serialised DataProfilingOutput.

        Parameters
        ----------
        profiling_input_json:
            JSON string matching the DataProfilingInput schema.
            Example::

                {
                  "dataset_name": "fraud_transactions",
                  "kaggle_dataset_url": "https://www.kaggle.com/datasets/...",
                  "compute_correlations": true,
                  "detect_pii": true,
                  "next_agent": "AMLAnalysisAgent"
                }
        """
        inp = DataProfilingInput.model_validate_json(profiling_input_json)
        result = await run_profiling(inp, code_interpreter)
        return result.model_dump_json(indent=2)

    return function_tool(profile_dataset, name_override="profile_dataset")


# ---------------------------------------------------------------------------
# Stand-alone agent builder
# ---------------------------------------------------------------------------


def build_data_profile_agent(
    client_manager: Any,
    code_interpreter: "CodeInterpreter",  # noqa: F821
) -> Agent:
    """Build a stand-alone DataProfileAgent.

    The agent:
    1. Accepts a natural-language or JSON request.
    2. Uses `code_interpreter` to execute the profiling code.
    3. Returns a final message that is ONLY the DataProfilingOutput JSON.

    Returns
    -------
        agents.Agent
    """
    return Agent(
        name="DataProfileAgent",
        instructions=DATA_PROFILE_SYSTEM_PROMPT,
        tools=[
            function_tool(
                code_interpreter.run_code,
                name_override="code_interpreter",
            )
        ],
        model=agents.OpenAIChatCompletionsModel(
            model=client_manager.configs.default_planner_model,
            openai_client=client_manager.openai_client,
        ),
        # Ensure the agent outputs the JSON envelope as its final message
        output_type=None,  # plain text (JSON string)
    )


# ---------------------------------------------------------------------------
# Convenience runner (for direct programmatic use)
# ---------------------------------------------------------------------------


async def run_data_profile_agent(
    agent: Agent,
    inp: DataProfilingInput,
    session_state: dict[str, Any],
) -> DataProfilingOutput:
    """Run the DataProfileAgent and return a typed DataProfilingOutput.

    Parameters
    ----------
    agent:
        Agent returned by ``build_data_profile_agent``.
    inp:
        Typed input describing the dataset to profile.
    session_state:
        Shared session state dict (same pattern as app.py).
    """
    from ..agent_session import get_or_create_session  # avoid circular imports

    session = get_or_create_session([], session_state)
    query = inp.model_dump_json(indent=2)

    result_stream = agents.Runner.run_streamed(agent, input=query, session=session)
    await result_stream.stream_events().__aiter__().__anext__()  # drain stream

    raw = result_stream.final_output or ""

    # Extract JSON from the final output
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        return DataProfilingOutput(
            status=ProfileStatus.FAILED,
            dataset_name=inp.dataset_name,
            next_agent=inp.next_agent,
            error_message=f"Could not locate JSON in agent output: {raw[:200]}",
        )

    try:
        return DataProfilingOutput.model_validate_json(raw[start:end])
    except Exception as exc:
        return DataProfilingOutput(
            status=ProfileStatus.FAILED,
            dataset_name=inp.dataset_name,
            next_agent=inp.next_agent,
            error_message=f"Parse error: {exc}",
        )
