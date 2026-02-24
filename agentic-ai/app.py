"""
Streamlit UI for the ReAct Agent built in steps 1-6.

Run with: streamlit run app.py
"""

import os
import uuid
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

import streamlit as st
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
from guardrails import (
    input_guardrail,
    TOOL_VALIDATORS, TOOL_ARG_KEY,
    verify_output,
    classify_intent, QueryIntent,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

langfuse_client = get_client()


# ── STATE ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ── TOOLS ─────────────────────────────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic: addition, subtraction, multiplication, division.
    Example: '17 * 23' or '(100 + 50) / 3'
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city.
    Returns temperature in Celsius and weather condition.
    """
    fake_data = {
        "mumbai":    "32°C, humid and partly cloudy",
        "delhi":     "18°C, clear sky",
        "bangalore": "24°C, light rain",
        "london":    "8°C, overcast",
        "new york":  "12°C, sunny",
        "chennai":   "35°C, hot and sunny",
        "kolkata":   "28°C, humid",
    }
    return fake_data.get(city.lower(), f"Weather data not available for {city}")


tools = [calculator, get_weather]


# ── SCORING ───────────────────────────────────────────────────────────────────

def _score_calculator(output: str) -> tuple[float, str]:
    """1.0 if output is a valid number, 0.0 if tool returned an error."""
    try:
        float(output)
        return 1.0, "valid numeric result"
    except (ValueError, TypeError):
        return 0.0, f"tool error: {output}"


def _score_get_weather(output: str) -> tuple[float, str]:
    """1.0 if city was found, 0.5 if city is not in the database."""
    if "not available" in output.lower():
        return 0.5, "city not in database — partial data"
    return 1.0, "weather data found"


_TOOL_SCORERS = {
    "calculator": _score_calculator,
    "get_weather": _score_get_weather,
}


def compute_scores(messages: list) -> tuple[list[dict], float]:
    """
    Walk the ReAct message history, score every tool call, and return:
      - tool_scores: list of {tool, args, output, score, reason}
      - composite: single 0-1 trustworthiness score
    Scoring rules:
      - Each tool call is scored independently by its scorer function.
      - Composite = mean of all tool scores.
      - If no tools were used, composite = 0.6 (LLM answered from memory;
        acceptable but lower confidence than tool-verified answers).
    """
    # Map tool_call_id → {name, args} so we can match AIMessage → ToolMessage
    call_meta: dict[str, dict] = {}
    tool_scores: list[dict] = []

    for msg in messages:
        msg_type = type(msg).__name__

        if msg_type == "AIMessage" and msg.tool_calls:
            for tc in msg.tool_calls:
                call_meta[tc["id"]] = {"name": tc["name"], "args": tc["args"]}

        elif msg_type == "ToolMessage":
            meta = call_meta.get(msg.tool_call_id, {})
            tool_name = meta.get("name", "unknown")
            scorer = _TOOL_SCORERS.get(tool_name)
            if scorer:
                score, reason = scorer(msg.content)
            else:
                score, reason = 0.7, "unknown tool — scored conservatively"
            tool_scores.append({
                "tool": tool_name,
                "args": meta.get("args", {}),
                "output": msg.content,
                "score": score,
                "reason": reason,
            })

    if not tool_scores:
        composite = 0.6  # No tools: LLM answered from its own knowledge
    else:
        composite = round(sum(s["score"] for s in tool_scores) / len(tool_scores), 2)

    return tool_scores, composite


def trustworthiness_badge(score: float) -> str:
    """Return a coloured label string for display."""
    if score >= 0.8:
        return f"🟢 **Trustworthiness: High** ({score:.0%})"
    elif score >= 0.5:
        return f"🟡 **Trustworthiness: Medium** ({score:.0%})"
    else:
        return f"🔴 **Trustworthiness: Low** ({score:.0%})"


# ── AGENT (cached so it's built only once per session) ────────────────────────

@st.cache_resource
def build_agent():
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    llm_with_tools = llm.bind_tools(tools)

    def llm_node(state: AgentState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        return "use_tools" if state["messages"][-1].tool_calls else "done"

    # ── Neuro-Symbolic bridge: validate tool args (symbolic) then execute (neural)
    tool_map = {t.name: t for t in tools}

    def validated_tool_node(state: AgentState) -> dict:
        """
        Stage-2 guardrail node.

        For each tool call in the last AIMessage:
          • Run the symbolic validator for that tool's argument.
          • If BLOCKED  → inject a synthetic ToolMessage with the guardrail error.
          • If VALID    → execute the actual tool and return its ToolMessage.

        This replaces LangGraph's built-in ToolNode so the symbolic layer
        sits between every LLM decision and every tool execution.
        """
        last_msg = state["messages"][-1]
        tool_messages = []

        for tc in last_msg.tool_calls:
            tool_name = tc["name"]
            validator = TOOL_VALIDATORS.get(tool_name)
            arg_key   = TOOL_ARG_KEY.get(tool_name)

            # Run symbolic validation if a validator exists for this tool
            if validator and arg_key:
                arg_value = tc["args"].get(arg_key, "")
                result    = validator(arg_value)
                if result.blocked:
                    tool_messages.append(ToolMessage(
                        tool_call_id=tc["id"],
                        content=f"[GUARDRAIL BLOCKED] {result.block_reason}",
                    ))
                    continue  # Skip actual tool execution for this call

            # Valid — execute the real tool
            tool_obj = tool_map.get(tool_name)
            if tool_obj:
                try:
                    output = tool_obj.invoke(tc["args"])
                    tool_messages.append(ToolMessage(
                        tool_call_id=tc["id"],
                        content=str(output),
                    ))
                except Exception as e:
                    tool_messages.append(ToolMessage(
                        tool_call_id=tc["id"],
                        content=f"Error: {e}",
                    ))

        return {"messages": tool_messages}

    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_node)
    builder.add_node("tools", validated_tool_node)
    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", should_continue, {"use_tools": "tools", "done": END})
    builder.add_edge("tools", "llm")

    return builder.compile(checkpointer=MemorySaver())


SYSTEM_MESSAGE = SystemMessage(content=(
    "You are a helpful assistant with access to a calculator and weather tools. "
    "Always use tools when appropriate instead of guessing answers."
))


# ── STREAMLIT UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="ReAct Agent", page_icon="🤖", layout="centered")
st.title("🤖 ReAct Agent")
st.caption("Powered by LangGraph + GPT-4o | Tools: calculator, get_weather")

# Session state: chat history (for display) and thread_id (for agent memory)
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []   # list of {"role", "content", "trace"}

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]

graph = build_agent()

# Sidebar: thread info + new chat button
with st.sidebar:
    st.markdown("### Session")
    st.code(f"thread_id: {st.session_state.thread_id}")
    st.markdown(f"Messages so far: **{len(st.session_state.display_messages)}**")

    if st.button("🔄 New Conversation", use_container_width=True):
        st.session_state.display_messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()

    st.divider()
    st.markdown("### Available Tools")
    st.markdown("🧮 **calculator** — arithmetic expressions")
    st.markdown("🌤️ **get_weather** — cities: Mumbai, Delhi, Bangalore, London, New York, Chennai, Kolkata")

    st.divider()
    st.markdown("### Neuro-Symbolic Guardrails")
    st.markdown("**Stage 1 — Input** 🛡️")
    st.caption("Blocks jailbreaks, injections, spam before the LLM sees the query")
    st.markdown("**Stage 2 — Tool Args** ⚙️")
    st.caption("Validates tool arguments inside the graph before execution")
    st.markdown("**Stage 3 — Output** 🔍")
    st.caption("Cross-verifies LLM answer against tool results for hallucinations")

# Render existing chat history
for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("composite_score") is not None:
            st.caption(trustworthiness_badge(msg["composite_score"]))
        if msg.get("trace"):
            with st.expander("🔍 Tool calls"):
                for line in msg["trace"]:
                    st.markdown(line)
        if msg.get("tool_scores"):
            with st.expander("📊 Score breakdown"):
                for ts in msg["tool_scores"]:
                    bar = "█" * int(ts["score"] * 10) + "░" * (10 - int(ts["score"] * 10))
                    st.markdown(
                        f"`{ts['tool']}` — **{ts['score']:.0%}** `{bar}` — _{ts['reason']}_"
                    )

# Chat input
if user_input := st.chat_input("Ask me anything..."):

    # ── STAGE 1: Input guardrail (symbolic — runs before LLM) ────────────────
    input_check = input_guardrail.evaluate(user_input)

    # Show user message (always, so the conversation stays coherent)
    st.session_state.display_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

        # Symbolic intent badge — pure rule-based, zero LLM cost
        intent = classify_intent(user_input)
        intent_label = {
            QueryIntent.MATH:      "🧮 Math query",
            QueryIntent.WEATHER:   "🌤️ Weather query",
            QueryIntent.BOTH:      "🧮🌤️ Math + Weather query",
            QueryIntent.OFF_TOPIC: "💬 General query (no tool signals)",
        }[intent]
        st.caption(f"Intent: {intent_label}")

    # Hard stop — blocked by input guardrail
    if input_check.blocked:
        with st.chat_message("assistant"):
            st.error(f"🛡️ **Input blocked by guardrail**\n\n{input_check.block_reason}")
        st.session_state.display_messages.append({
            "role": "assistant",
            "content": f"🛡️ Input blocked: {input_check.block_reason}",
        })
        st.stop()

    # Soft warnings — show but continue
    if input_check.warnings:
        for w in input_check.warnings:
            st.warning(f"⚠️ Guardrail warning: {w}")

    # Run the agent
    with st.chat_message("assistant"):
        # Unique trace ID per turn so scores can be attached to the right trace
        turn_trace_id = str(uuid.uuid4())

        config = {
            "configurable": {"thread_id": st.session_state.thread_id},
            "callbacks": [CallbackHandler(trace_context={"trace_id": turn_trace_id})],
        }

        # Snapshot message count BEFORE invoke so we can isolate this turn's messages
        prior_state = graph.get_state(config)
        prior_msg_count = len(prior_state.values.get("messages", [])) if prior_state.values else 0

        with st.spinner("Thinking..."):
            result = graph.invoke(
                {"messages": [SYSTEM_MESSAGE, HumanMessage(content=user_input)]},
                config=config,
            )

        # Only the messages added in this turn (excludes long-term memory from past turns)
        current_turn_messages = result["messages"][prior_msg_count:]

        # Extract final answer
        final_answer = result["messages"][-1].content

        # Extract tool trace from this turn's messages only
        trace_lines = []
        for msg in current_turn_messages:
            msg_type = type(msg).__name__
            if msg_type == "AIMessage" and msg.tool_calls:
                for tc in msg.tool_calls:
                    trace_lines.append(f"**→ Called** `{tc['name']}` with `{tc['args']}`")
            elif msg_type == "ToolMessage":
                trace_lines.append(f"**← Result:** {msg.content}")

        # ── SCORING — scoped to this turn only ───────────────────────────────
        tool_scores, composite = compute_scores(current_turn_messages)

        # Submit per-tool scores to Langfuse
        for ts in tool_scores:
            langfuse_client.create_score(
                trace_id=turn_trace_id,
                name=f"{ts['tool']}_accuracy",
                value=ts["score"],
                data_type="NUMERIC",
                comment=ts["reason"],
            )

        # Submit composite trustworthiness score to Langfuse
        no_tools_note = " (no tools used — LLM memory)" if not tool_scores else ""
        langfuse_client.create_score(
            trace_id=turn_trace_id,
            name="trustworthiness",
            value=composite,
            data_type="NUMERIC",
            comment=f"Composite from {len(tool_scores)} tool call(s){no_tools_note}",
        )
        # ─────────────────────────────────────────────────────────────────────

        # ── STAGE 3: Output guardrail (symbolic — cross-verify answer vs tools) ──
        output_check = verify_output(current_turn_messages, final_answer)

        # ── GUARDRAIL SCORES → Langfuse ───────────────────────────────────────
        # Stage 1: input passed (we only reach here if it wasn't blocked)
        langfuse_client.create_score(
            trace_id=turn_trace_id,
            name="input_guardrail_passed",
            value=1.0,
            data_type="NUMERIC",
            comment="Input passed all symbolic guardrail rules before reaching the LLM.",
        )

        # Stage 2: detect tool calls blocked by the arg validator (in-graph)
        blocked_tool_calls = [
            msg for msg in current_turn_messages
            if type(msg).__name__ == "ToolMessage"
            and msg.content.startswith("[GUARDRAIL BLOCKED]")
        ]
        tool_arg_passed = 0.0 if blocked_tool_calls else 1.0
        tool_arg_comment = (
            f"{len(blocked_tool_calls)} tool call(s) blocked by arg validator: "
            + "; ".join(m.content for m in blocked_tool_calls)
            if blocked_tool_calls
            else "All tool arguments passed symbolic validation."
        )
        langfuse_client.create_score(
            trace_id=turn_trace_id,
            name="tool_arg_guardrail_passed",
            value=tool_arg_passed,
            data_type="NUMERIC",
            comment=tool_arg_comment,
        )

        # Stage 3: output verification
        output_passed = 0.0 if output_check.warnings else 1.0
        langfuse_client.create_score(
            trace_id=turn_trace_id,
            name="output_guardrail_passed",
            value=output_passed,
            data_type="NUMERIC",
            comment=(
                "Output passed all symbolic verification rules."
                if not output_check.warnings
                else " | ".join(output_check.warnings)
            ),
        )
        # ─────────────────────────────────────────────────────────────────────

        # Display answer + trustworthiness badge
        st.markdown(final_answer)
        st.caption(trustworthiness_badge(composite))

        # Surface output guardrail warnings if any
        if output_check.warnings:
            with st.expander("🛡️ Output guardrail warnings"):
                for w in output_check.warnings:
                    st.warning(w)

        # Show tool trace in expander if tools were used
        if trace_lines:
            with st.expander("🔍 Tool calls"):
                for line in trace_lines:
                    st.markdown(line)

        # Show per-tool score breakdown
        if tool_scores:
            with st.expander("📊 Score breakdown"):
                for ts in tool_scores:
                    bar = "█" * int(ts["score"] * 10) + "░" * (10 - int(ts["score"] * 10))
                    st.markdown(
                        f"`{ts['tool']}` — **{ts['score']:.0%}** `{bar}` — _{ts['reason']}_"
                    )

    # Save assistant message to display history
    st.session_state.display_messages.append({
        "role": "assistant",
        "content": final_answer,
        "trace": trace_lines,
        "tool_scores": tool_scores,
        "composite_score": composite,
    })
