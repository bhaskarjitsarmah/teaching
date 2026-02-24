"""
STEP 4: The ReAct Agent — wiring the full reason → act → observe loop.

Key concepts introduced:
  - Conditional edges: routing logic based on state
  - ToolNode: built-in LangGraph node that executes tool calls
  - The ReAct loop: how LLM and tools cycle until a final answer

Run with: python step4_react_agent.py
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
from langgraph.prebuilt import ToolNode   # built-in node that runs tools

load_dotenv()


# --- STATE ---
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --- TOOLS ---
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic: addition, subtraction, multiplication, division.
    Example input: '17 * 23' or '(100 + 50) / 3'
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


# --- LLM ---
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)
llm_with_tools = llm.bind_tools(tools)


# --- NODES ---

def llm_node(state: AgentState) -> dict:
    """Call the LLM. It will either request a tool or give a final answer."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ToolNode is a built-in LangGraph node.
# It looks at the last AIMessage, finds all tool_calls in it,
# runs each tool, and returns ToolMessage(s) with the results.
tool_node = ToolNode(tools)


# --- CONDITIONAL EDGE ---
# This function decides where to go AFTER the llm_node runs.
# It's not a node — it's a routing function.

def should_continue(state: AgentState) -> str:
    """Return 'use_tools' if LLM made tool calls, else 'done'."""
    last_message = state["messages"][-1]

    if last_message.tool_calls:   # AIMessage has pending tool calls
        return "use_tools"
    else:                         # AIMessage has a text answer, we're done
        return "done"


# --- BUILD THE GRAPH ---
builder = StateGraph(AgentState)

# Add nodes
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)

# Entry point
builder.add_edge(START, "llm")

# Conditional edge from llm_node:
# should_continue() returns a string → maps to the next node
builder.add_conditional_edges(
    "llm",                              # from this node
    should_continue,                    # run this function to decide
    {
        "use_tools": "tools",           # "use_tools" → go to tool_node
        "done":      END,               # "done"      → stop
    }
)

# After tools run, always go back to LLM (the loop!)
builder.add_edge("tools", "llm")

graph = builder.compile()


# --- RUN ---
if __name__ == "__main__":
    questions = [
        "What is (456 * 23) + 789?",
        "What's the weather in Mumbai and what is 100 / 4?",
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"USER: {question}")
        print('='*60)

        result = graph.invoke({
            "messages": [
                SystemMessage(content=(
                    "You are a helpful assistant with access to a calculator "
                    "and weather tools. Always use tools when appropriate "
                    "instead of guessing answers."
                )),
                HumanMessage(content=question),
            ]
        })

        # Walk through message history to show the full ReAct trace
        for msg in result["messages"]:
            msg_type = type(msg).__name__
            if msg_type == "HumanMessage":
                print(f"\n[Human]  {msg.content}")
            elif msg_type == "AIMessage":
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"\n[AI → Tool call]  {tc['name']}({tc['args']})")
                else:
                    print(f"\n[AI → Final answer]  {msg.content}")
            elif msg_type == "ToolMessage":
                print(f"[Tool result]  {msg.content}")
