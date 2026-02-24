"""
STEP 1: Core Concepts — The absolute minimum LangGraph program.

This is NOT yet an agent. It's just a graph with two nodes to show
how state flows through a graph.

Run with: python step1_concepts.py
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# --- STATE ---
# State is a TypedDict that every node reads from and writes to.
# It's the single source of truth flowing through the graph.

class MyState(TypedDict):
    messages: list[str]   # accumulates messages as we go
    step_count: int        # tracks how many nodes we've visited


# --- NODES ---
# A node is just a function: (state) -> partial state update
# You only need to return the keys you want to UPDATE, not the full state.

def node_a(state: MyState) -> dict:
    print(f"[node_a] Received state: {state}")
    return {
        "messages": state["messages"] + ["Hello from node_a!"],
        "step_count": state["step_count"] + 1,
    }

def node_b(state: MyState) -> dict:
    print(f"[node_b] Received state: {state}")
    return {
        "messages": state["messages"] + ["Hello from node_b!"],
        "step_count": state["step_count"] + 1,
    }


# --- BUILD THE GRAPH ---
builder = StateGraph(MyState)

# Add nodes
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)

# Add edges: START → node_a → node_b → END
builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", END)

# Compile (validates the graph and returns a runnable)
graph = builder.compile()


# --- RUN ---
if __name__ == "__main__":
    initial_state = {"messages": [], "step_count": 0}
    final_state = graph.invoke(initial_state)

    print("\n--- FINAL STATE ---")
    for msg in final_state["messages"]:
        print(f"  {msg}")
    print(f"  Steps taken: {final_state['step_count']}")
