"""
STEP 3: Define tools and bind them to the LLM.

Key concepts introduced:
  - @tool decorator: turns a Python function into a LangChain tool
  - llm.bind_tools(): tells the LLM what tools are available
  - Tool calling flow: LLM returns AIMessage with tool_calls, NOT a text answer

Run with: python step3_tools.py
"""

import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


# --- DEFINE TOOLS ---
# @tool does three things:
#   1. Uses the function name as the tool name
#   2. Uses the docstring as the tool description (LLM reads this to decide when to use it)
#   3. Uses the type hints to build the input schema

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
        return f"Error evaluating expression: {e}"


@tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city.
    Returns temperature in Celsius and weather condition.
    """
    # Fake data — in a real agent this would call a weather API
    fake_data = {
        "mumbai":    "32°C, humid and partly cloudy",
        "delhi":     "18°C, clear sky",
        "bangalore": "24°C, light rain",
        "london":    "8°C, overcast",
        "new york":  "12°C, sunny",
    }
    return fake_data.get(city.lower(), f"Weather data not available for {city}")


tools = [calculator, get_weather]


# --- BIND TOOLS TO LLM ---
# bind_tools() sends the tool schemas to the LLM in the system prompt.
# The LLM can now say "I want to call calculator with {'expression': '17*23'}"
# instead of computing it itself.

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)
llm_with_tools = llm.bind_tools(tools)


# --- SEE WHAT A TOOL CALL LOOKS LIKE ---
if __name__ == "__main__":
    # Ask something that should trigger a tool call
    messages = [HumanMessage("What is 17 * 23?")]
    response = llm_with_tools.invoke(messages)

    print("=== Response type:", type(response).__name__)
    print("=== Content:", repr(response.content))
    print("=== Tool calls:", response.tool_calls)

    print("\n--- What this means ---")
    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"  LLM wants to call: {tc['name']}({tc['args']})")
        print("  The LLM did NOT answer directly — it deferred to the tool.")
    else:
        print("  LLM answered directly (no tool call).")
