"""
STEP 5: Memory via Checkpointing.

Key concepts introduced:
  - MemorySaver: in-memory checkpointer that saves state between invoke() calls
  - thread_id: identifies a conversation — same thread_id = same memory
  - config dict: how you pass thread_id to graph.invoke()

Without checkpointer → each invoke() starts fresh, agent forgets everything.
With checkpointer    → state is saved and restored using thread_id as the key.

Run with: python step5_memory.py
"""

import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver   # <-- new

load_dotenv()


# --- STATE, TOOLS, LLM (same as before) ---

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic: addition, subtraction, multiplication, division.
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
    }
    return fake_data.get(city.lower(), f"Weather data not available for {city}")


tools = [calculator, get_weather]

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)
llm_with_tools = llm.bind_tools(tools)

SYSTEM_MESSAGE = SystemMessage(content=(
    "You are a helpful assistant with access to a calculator and weather tools. "
    "Always use tools when appropriate instead of guessing answers."
))


def llm_node(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    if state["messages"][-1].tool_calls:
        return "use_tools"
    return "done"


tool_node = ToolNode(tools)

builder = StateGraph(AgentState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", should_continue, {"use_tools": "tools", "done": END})
builder.add_edge("tools", "llm")


# --- THE ONLY CHANGE: pass a checkpointer when compiling ---
# MemorySaver stores state in a Python dict in RAM.
# In production you'd swap this for SqliteSaver or PostgresSaver.

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)   # <-- that's it!


def chat(graph, thread_id: str, user_input: str):
    """Send one message to the agent and print the response."""

    # config carries the thread_id — this is how LangGraph knows
    # which saved state to load before running and save to after.
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {"messages": [SYSTEM_MESSAGE, HumanMessage(content=user_input)]},
        config=config,       # <-- pass thread_id here
    )

    response = result["messages"][-1].content
    total_msgs = len(result["messages"])
    print(f"AI: {response}")
    print(f"   [thread={thread_id} | total messages in memory: {total_msgs}]\n")


# --- RUN: demonstrate memory working across multiple invoke() calls ---
if __name__ == "__main__":

    # ── CONVERSATION 1 (thread_id = "user_abc") ──────────────────────
    print("=" * 60)
    print("CONVERSATION 1  (thread: user_abc)")
    print("=" * 60)

    chat(graph, "user_abc", "Hi! My name is Bhaskar.")
    chat(graph, "user_abc", "What is 42 * 7?")
    chat(graph, "user_abc", "What was the first thing I told you?")  # tests memory!

    # ── CONVERSATION 2 (thread_id = "user_xyz") ──────────────────────
    print("=" * 60)
    print("CONVERSATION 2  (thread: user_xyz)  — separate user, no shared memory")
    print("=" * 60)

    chat(graph, "user_xyz", "What was the first thing the previous user told you?")  # should not know!
