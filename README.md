# Magic: The Gathering (MTG) AI Strategy Agent

An autonomous multi-agent AI system designed to analyze game states, formulate strategies, execute decisions, and provide grounded natural-language explanations for *Magic: The Gathering*.

---

## Key Highlights

- **Model Context Protocol (MCP)**: Decoupled data layer exposing 8 structured card and game-state tools.
- **Distributed Agent-to-Agent (A2A)**: Five specialized FastAPI microservices (`:8101`–`:8105`) communicating via HTTP wire calls, fully audited in `a2a_trace.jsonl`.
- **LangGraph Orchestration**: Cyclic state graph coordinating state extraction, opponent profiling, strategy scoring, decision ensembling, and explanation generation.
- **Hybrid Modeling**: Self-attention Transformer baseline trained via behavioral cloning alongside Reinforcement Learning policy evaluation with reward-shaping ablations.
- **Explainability**: Real-time grounded natural language rationale citing exact life differentials, open mana, and strategic goals.

---

## Architecture Overview

```mermaid
graph TD
    Orch[Orchestrator Agent - LangGraph] -->|1. analyze_state| GSA[Game State Agent :8101]
    GSA -->|2. state_summary| OA[Opponent Analysis Agent :8103]
    OA -->|3. opponent_profile| SA[Strategy Agent :8102]
    SA -->|4. strategy_scores| DA[Decision Agent :8104]
    DA -->|5. chosen_action| EA[Explanation Agent :8105]
    EA -->|6. grounded_explanation| Orch

    GSA -.->|Tool Queries| MCP[MCP Server :9000]
    SA -.->|Tool Queries| MCP
    MCP -.-> DB[(AllCards.json & Deck Files)]
    Orch -.->|Wire Traces| Trace[(a2a_trace.jsonl)]