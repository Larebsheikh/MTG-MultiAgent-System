# Magic: The Gathering AI Strategy Agent — System Architecture

## 1. System Overview
This project implements an autonomous Multi-Agent AI system for Magic: The Gathering (MTG). The architecture decouples data access through the Model Context Protocol (MCP), coordinates five specialized sub-agents over Agent-to-Agent (A2A) message passing via LangGraph, and combines a Transformer self-attention evaluator with Reinforcement Learning (RL) reward shaping.

---

## 2. Mermaid Architecture Diagram

```mermaid
graph TD
    subgraph Orchestration Layer
        Orch[Orchestrator Agent - LangGraph StateGraph]
    end

    subgraph A2A Independent Agent Services
        GSA[Game State Agent :8101]
        OA[Opponent Analysis Agent :8103]
        SA[Strategy Agent :8102]
        DA[Decision Agent :8104]
        EA[Explanation Agent :8105]
    end

    subgraph Tool & Data Layer
        MCP[MCP Knowledge Server :9000]
        DB[(AllCards.json & Deck Files)]
        Trace[(a2a_trace.jsonl)]
    end

    subgraph Decision Engine
        RL[RL Policy / Reward Model]
        TR[Transformer Self-Attention Model]
    end

    %% Workflow Connections
    Orch -->|1. analyze_state| GSA
    GSA -->|2. state_summary| OA
    OA -->|3. opponent_profile| SA
    SA -->|4. strategy_scores| DA
    DA -->|Evaluate Candidates| RL
    DA -->|Evaluate States| TR
    DA -->|5. chosen_action| EA
    EA -->|6. grounded_explanation| Orch

    %% Data & Audit Connections
    GSA -.->|get_game_state, get_legal_actions| MCP
    SA -.->|get_card_info, calculate_stats| MCP
    MCP -.->|Query Dataset| DB
    Orch -.->|Log Inter-Agent Messages| Trace