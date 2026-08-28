import json
import os
import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Dict, Any, List

TRACE_LOG_PATH = os.path.join(os.path.abspath("."), "a2a_trace.jsonl")

# Agent Endpoints
URL_GAME_STATE  = "http://127.0.0.1:8101/message"
URL_STRATEGY    = "http://127.0.0.1:8102/message"
URL_OPPONENT    = "http://127.0.0.1:8103/message"
URL_DECISION    = "http://127.0.0.1:8104/message"
URL_EXPLANATION = "http://127.0.0.1:8105/message"

class AgentState(TypedDict):
    raw_game_state: Dict[str, Any]
    legal_actions: List[Dict[str, Any]]
    summary: Dict[str, Any]
    opponent_prediction: str
    strategic_plan: str
    chosen_action: Dict[str, Any]
    explanation: str

def call_agent_http(url: str, sender: str, task: str, payload: dict) -> dict:
    try:
        resp = requests.post(url, json={"sender": sender, "task": task, "payload": payload}, timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}

def game_state_agent(state: AgentState):
    resp = call_agent_http(URL_GAME_STATE, "orchestrator", "analyze_state", {"raw_state": state["raw_game_state"]})
    summary = resp.get("summary", {"life_diff": 0, "mana": state["raw_game_state"].get("agent_mana", 0)})
    return {"summary": summary, "legal_actions": state.get("legal_actions", [])}

def opponent_agent(state: AgentState):
    resp = call_agent_http(URL_OPPONENT, "orchestrator", "analyze_opponent", {"summary": state.get("summary", {}), "raw_state": state["raw_game_state"]})
    prof = resp.get("profile", {})
    pred = f"Opponent classified as {prof.get('archetype', 'aggro')} (Threat: {prof.get('threat', 'medium')})"
    return {"opponent_prediction": pred}

def strategy_agent(state: AgentState):
    resp = call_agent_http(URL_STRATEGY, "orchestrator", "score_strategies", {"raw_state": state["raw_game_state"]})
    return {"strategic_plan": resp.get("strategic_plan", "Curve out lands and creatures")}

def decision_agent(state: AgentState):
    resp = call_agent_http(URL_DECISION, "orchestrator", "decide", {"legal_actions": state.get("legal_actions", [])})
    choice = resp.get("chosen_action")
    if not choice:
        legal = state.get("legal_actions", [])
        choice = legal[0] if legal else {"action": "pass_turn"}
    return {"chosen_action": choice}

def explanation_agent(state: AgentState):
    payload = {
        "chosen_action": state["chosen_action"],
        "strategic_plan": state["strategic_plan"],
        "summary": state.get("summary", {})
    }
    resp = call_agent_http(URL_EXPLANATION, "orchestrator", "explain", payload)
    return {"explanation": resp.get("explanation", "Action executed according to plan.")}

def build_mtg_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("game_state_agent", game_state_agent)
    graph.add_node("opponent_agent", opponent_agent)
    graph.add_node("strategy_agent", strategy_agent)
    graph.add_node("decision_agent", decision_agent)
    graph.add_node("explanation_agent", explanation_agent)

    graph.add_edge(START, "game_state_agent")
    graph.add_edge("game_state_agent", "opponent_agent")
    graph.add_edge("opponent_agent", "strategy_agent")
    graph.add_edge("strategy_agent", "decision_agent")
    graph.add_edge("decision_agent", "explanation_agent")
    graph.add_edge("explanation_agent", END)

    return graph.compile()