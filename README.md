# Agent From Scratch

A Python project exploring the fundamentals of building AI agents from scratch using [LangGraph](https://python.langchain.com/docs/langgraph) and [LangChain](https://python.langchain.com/docs/get_started/introduction).

## Project Overview

This project is set up using `uv` for modern, fast dependency management. It contains experimental Jupyter Notebooks demonstrating various LLM workflows and state graphs — from a simple single-node LLM call all the way to a Human-in-the-Loop agent with real API integration.

---

## Experiments

### 1. Simple LLM Workflow — `simple_llm_workflow.ipynb`

A single-node stateless LLM workflow. Takes a question, sends it to Groq, and returns the answer. No memory, no tools, no branching.

```
User provides question
        ↓
   LLMState dict  { question: "...", answer: "" }
        ↓
   chat_llm node  →  sends to Groq AI  →  gets answer
        ↓
   LLMState dict  { question: "...", answer: "..." }
        ↓
   Print answer
```

---

### 2. Sentiment Review Reply Workflow — `sentiment_review_reply_workflow.ipynb`

Reads a customer review, detects sentiment, and routes to the correct response node. Introduces **conditional branching** and **structured output**.

```
         START
           ↓
     find_sentiment
    (positive or negative?)
           ↓
    ┌──────┴──────┐
 positive       negative
    ↓               ↓
positive_        run_diagnosis
response         (what type? tone? urgency?)
    ↓               ↓
   END         negative_response
               (empathetic reply)
                    ↓
                   END
```

---

### 3. Simple RAG Agent — `003_simple_rag_agent.ipynb`

A Retrieval-Augmented Generation (RAG) agent for a gym chatbot. Stores gym documents in a Chroma vector database and retrieves relevant context before answering. Introduces **tools**, **tool routing**, and **vector search**.

```
User Question
     ↓
  AI Agent  ──decides──→  retriever_tool  ──searches──→  Chroma DB (gym docs)
     ↓                                                          ↓
  Gets context  ←──────────────────────────────────────  Top 3 docs returned
     ↓
  Generates final answer
```

---

### 4. X Post Generator Workflow — `4_X_post_generator_workflow.ipynb`

An automated tweet writer that generates, evaluates, and optimises a tweet in a loop until it meets quality standards or hits a max retry limit. Introduces **multi-LLM collaboration**, **loops**, and **history tracking**.

```
START
  ↓
generate_tweet
  ↓
evaluate_tweet
  ↓
route_evaluation
  ├── approved ──────────────────→ END
  └── needs_improvement
          ↓
      optimize_tweet
          ↓
      evaluate_tweet   ← loops back here
          ↓
      route_evaluation
          ├── approved ──────────→ END
          └── max_iteration hit → END
```

---

### 5. Chatbot with InMemory Saver — `5_Chatbot_with_InMemory_Saver.ipynb`

A multi-turn chatbot using `InMemorySaver` as a checkpointer. Maintains conversation history across multiple `.invoke()` calls within the same session using `thread_id`.

---

### 6. SQLite Saver Chatbot — `6_sqlite_saver.py`

A persistent chatbot that saves conversation history to a `.sqlite` file on disk. Unlike `InMemorySaver`, history survives kernel restarts and program restarts.

```
Program starts
      ↓
SQLite file opened (or created)
      ↓
Load previous history for thread_id
      ↓
┌─────────────────────────────────┐
│  User types message             │
│         ↓                       │
│  HumanMessage added to history  │
│         ↓                       │
│  Full history sent to LLM       │
│         ↓                       │
│  AI reply appended to history   │
│         ↓                       │
│  State saved to .sqlite file ✅  │
│         ↓                       │
│  Print AI reply                 │
│         ↓                       │
│  Loop again...                  │
└─────────────────────────────────┘
      ↓
User types "exit" → program ends
      ↓
Next time program runs → history still there!
```

---

### 7. Persistence & Time Travel — `7_persistance.ipynb`

Demonstrates three advanced LangGraph persistence features using a joke generator graph: state inspection, time travel (re-run from any past checkpoint), and fault tolerance (resume after a crash).

```
Run normally:
  topic → [checkpoint] → joke → [checkpoint] → explanation → [checkpoint]

Time travel:
  Pick any checkpoint → re-run from there → new result

Fault tolerance:
  Crash mid-run → resume → continues from last saved checkpoint
```

---

### 8. Tools Agent — `8_tools.ipynb`

A tool-using chatbot with three real tools: DuckDuckGo web search, a stock price fetcher (Alpha Vantage API), and a calculator. Introduces **`ToolNode`**, **`tools_condition`**, and **multi-tool chaining**.

```
START
  ↓
chat_node (LLM decides)
  ↓
tools_condition
  ├── no tool needed ──────────────→ END
  └── tool needed
          ↓
      tool_node (runs the function)
          ↓
      chat_node (LLM reads tool result, may call another tool)
          ↓
      tools_condition → END (or another tool)
```

---

### 9. Human-in-the-Loop (HITL) — `9_HITL.ipynb`

A LinkedIn post generator that pauses for human review after every draft. The human can give feedback (AI rewrites) or type `"approved"` (post is published to LinkedIn via the API). Introduces **`interrupt()`**, **`Command(resume=...)`**, and real LinkedIn API integration.

```
START
  ↓
generate_draft  (AI writes post)
  ↓
ask_for_feedback
  ↓
⏸️ INTERRUPT — graph pauses here, waits for human
  ↓ (human resumes with Command(resume={id: "feedback text"}))
decide_next
  ├── "approved" ──────────────────→ post_to_linkedin → END
  └── "revise"
          ↓
      revise_draft  (AI rewrites)
          ↓
      ask_for_feedback
          ↓
      ⏸️ INTERRUPT again...
```

---

## Setup & Installation

This project uses `uv` for environment management.

1. Ensure you have [uv](https://github.com/astral-sh/uv) installed.
2. Clone the repository:
   ```bash
   git clone https://github.com/ramesitexp/simple_langraph_workflow.git
   cd simple_langraph_workflow
   ```
3. Sync the dependencies and create the virtual environment:
   ```bash
   uv sync
   ```
4. Configure your environment variables by creating a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   LINKEDIN_ACCESS_TOKEN=your_linkedin_token_here
   LINKEDIN_AUTHOR_URN=urn:li:person:your_id_here
   ```

---

## Dependencies

- `langgraph`
- `langgraph-checkpoint-sqlite`
- `langchain-openai`
- `langchain-community`
- `langchain-google-genai`
- `chromadb`
- `ddgs`
- `python-dotenv`
- `ipykernel`

*Requires Python >= 3.11*
