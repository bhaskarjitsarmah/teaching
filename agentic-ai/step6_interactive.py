"""
STEP 6: Interactive CLI — the complete agent, live.

Everything from steps 1-5 combined:
  - StateGraph with AgentState
  - LLM node with bind_tools
  - ToolNode with calculator + get_weather
  - ReAct loop via conditional edges
  - MemorySaver checkpointer with thread_id

Type your message and press Enter. Type 'quit' to exit, 'new' to start a fresh thread.

Run with: python step6_interactive.py
"""

import os
import uuid
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()


# ── STATE ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ── TOOLS ────────────────────────────────────────────────────────────────────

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


# ── LLM ──────────────────────────────────────────────────────────────────────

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


# ── NODES & EDGES ─────────────────────────────────────────────────────────────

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

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# ── INTERACTIVE LOOP ──────────────────────────────────────────────────────────

def run_agent(user_input: str, thread_id: str) -> str:
    """Run one turn of the agent and return the AI's response."""
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {"messages": [SYSTEM_MESSAGE, HumanMessage(content=user_input)]},
        config=config,
    )

    # Show the ReAct trace for any tool calls that happened
    for msg in result["messages"]:
        msg_type = type(msg).__name__
        if msg_type == "AIMessage" and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"   [tool call]  {tc['name']}({tc['args']})")
        elif msg_type == "ToolMessage":
            print(f"   [tool result] {msg.content}")

    return result["messages"][-1].content


def main():
    thread_id = str(uuid.uuid4())[:8]   # short random ID for this session

    print("=" * 60)
    print("  ReAct Agent — Interactive CLI")
    print("  Tools available: calculator, get_weather")
    print("  Commands: 'quit' to exit | 'new' for a fresh thread")
    print("=" * 60)
    print(f"  Session thread: {thread_id}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "new":
            thread_id = str(uuid.uuid4())[:8]
            print(f"\n[New thread started: {thread_id}]\n")
            continue

        response = run_agent(user_input, thread_id)
        print(f"AI: {response}\n")


if __name__ == "__main__":
    main()
