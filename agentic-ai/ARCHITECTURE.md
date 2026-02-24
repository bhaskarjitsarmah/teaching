# Agentic AI — Architecture Diagram

## Application Architecture

```mermaid
flowchart TD
    subgraph UI["User Interface"]
        streamlit["Streamlit Web App\n(app.py)"]
        cli["Interactive CLI\n(step6_interactive.py)"]
    end

    subgraph Agent["ReAct Agent Core"]
        state["Agent State\n(TypedDict: messages)"]
        llm_node["LLM Node\nGPT-4o via ChatOpenAI"]
        router{"should_continue?\nTool calls present?"}
        tool_node["Tool Node\nLangGraph ToolNode"]
        END(["END"])
    end

    subgraph Tools["Registered Tools"]
        calc["calculator\neval(expression)"]
        weather["get_weather\nHardcoded city DB"]
    end

    subgraph Memory["Persistence"]
        memsaver["MemorySaver\nCheckpointer"]
        thread["thread_id\nSession Management"]
    end

    subgraph Observability["Observability (app.py only)"]
        langfuse["Langfuse Cloud\nTrace Collection"]
        scoring["Trustworthiness Scoring\n0.0 – 1.0 per tool"]
    end

    subgraph External["External APIs"]
        openai_api["OpenAI API\n(via Institutional Proxy)\naibe.mygreatlearning.com"]
        langfuse_api["Langfuse Cloud API\ncloud.langfuse.com"]
    end

    %% User input flow
    streamlit -->|"user query"| state
    cli -->|"user query"| state

    %% Agent loop
    state --> llm_node
    llm_node -->|"decision"| router
    router -->|"yes — use_tools"| tool_node
    router -->|"no — done"| END
    tool_node -->|"ToolMessage results"| state
    tool_node --> calc
    tool_node --> weather

    %% Memory
    state <-->|"persist / restore"| memsaver
    thread -->|"config key"| memsaver

    %% Observability
    llm_node -->|"trace callback"| langfuse
    tool_node -->|"tool results"| scoring
    scoring -->|"submit scores"| langfuse

    %% External connections
    llm_node -->|"inference request"| openai_api
    langfuse -->|"traces & scores"| langfuse_api
```

---

## Learning Progression

```mermaid
flowchart LR
    s1["Step 1\nCore Concepts\nStateGraph basics"]
    s2["Step 2\nLLM Node\nGPT-4o integration"]
    s3["Step 3\nTools\n@tool binding"]
    s4["Step 4\nReAct Agent\nConditional routing"]
    s5["Step 5\nMemory\nMemorySaver + thread_id"]
    s6["Step 6\nInteractive CLI\nSession loop"]
    app["app.py\nStreamlit UI\n+ Langfuse observability\n+ Trustworthiness scoring"]

    s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> app
```

---

## Data Flow (app.py — Single Turn)

```mermaid
sequenceDiagram
    actor User
    participant Streamlit
    participant AgentGraph
    participant GPT4o as GPT-4o (OpenAI Proxy)
    participant ToolNode
    participant Langfuse

    User->>Streamlit: Submit query
    Streamlit->>AgentGraph: graph.invoke(messages, thread_id)
    AgentGraph->>GPT4o: LLM inference (with tool schemas)
    GPT4o-->>AgentGraph: AIMessage (with tool_calls)
    AgentGraph->>ToolNode: Execute tools
    ToolNode-->>AgentGraph: ToolMessages (results)
    AgentGraph->>GPT4o: LLM inference (with tool results)
    GPT4o-->>AgentGraph: Final AIMessage
    AgentGraph-->>Streamlit: Return updated state
    Streamlit->>Streamlit: Compute trustworthiness score
    Streamlit->>Langfuse: Submit trace + scores
    Streamlit-->>User: Display answer + score badge + tool trace
```

---

## Tool Scoring Logic

| Tool | Condition | Score |
|------|-----------|-------|
| `calculator` | Valid numeric result | 1.0 |
| `calculator` | Error in evaluation | 0.0 |
| `get_weather` | City found in DB | 1.0 |
| `get_weather` | City not in DB | 0.5 |
| *(no tools used)* | — | 0.6 (default) |

**Composite score** = mean of all per-tool scores → submitted to Langfuse as `trustworthiness`.
