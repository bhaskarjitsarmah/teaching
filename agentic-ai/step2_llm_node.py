"""
STEP 2: Add a real LLM node.

Here we replace plain strings with LangChain message objects and wire
in GPT-4o. This is still NOT an agent — there's no tool loop yet.
It's just: user input → LLM → response.

Key concept introduced: Annotated state with add_messages reducer.
A "reducer" controls HOW state updates are merged.
  - Default: last write wins (overwrites)
  - add_messages: appends new messages to the existing list

Run with: python step2_llm_node.py  (reads credentials from .env automatically)
"""

import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Load OPENAI_API_KEY and OPENAI_BASE_URL from .env file
load_dotenv()


# --- STATE ---
# The Annotated[list, add_messages] is the key pattern in LangGraph.
# It means: "when updating 'messages', APPEND don't overwrite".
# Without this, every node would blow away the previous messages.

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --- LLM ---
# api_key and base_url are read from OPENAI_API_KEY and OPENAI_BASE_URL env vars
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),   # None if not set → uses OpenAI default
)


# --- NODE ---
def llm_node(state: AgentState) -> dict:
    """Call the LLM with the current message history."""
    response = llm.invoke(state["messages"])
    # Return only the new message — add_messages will append it
    return {"messages": [response]}


# --- GRAPH ---
builder = StateGraph(AgentState)
builder.add_node("llm", llm_node)
builder.add_edge(START, "llm")
builder.add_edge("llm", END)
graph = builder.compile()


# --- RUN ---
if __name__ == "__main__":
    user_input = "What is 17 * 23? Show your reasoning."

    print(f"User: {user_input}\n")

    result = graph.invoke({
        "messages": [HumanMessage(content=user_input)]
    })

    # The last message is the AI's response
    ai_response = result["messages"][-1]
    print(f"AI: {ai_response.content}")
    print(f"\nMessage history has {len(result['messages'])} message(s)")
