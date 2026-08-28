import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Dict, Any, List
import json
import os
import time

TRACE_LOG_PATH = os.path.join(os.path.abspath("."), "a2a_trace.jsonl")

def log_trace(sender: str, receiver: str, task: str, payload: dict):
    entry = {
        "timestamp": time.time(),
        "from": sender,
        "to": receiver,
        "task": task,
        "payload": payload
    }
    with open(TRACE_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

# Base Schema
class A2AMessage(BaseModel):
    sender: str
    task: str
    payload: Dict[str, Any]

# 1. Game State Agent App (:8101)
app_game_state = FastAPI()
@app_game_state.post("/message")
async def handle_game_state(msg: A2AMessage):
    raw = msg.payload.get("raw_state", {})
    summary = {
        "life_diff": raw.get("agent_life", 20) - raw.get("opponent_life", 20),
        "mana": raw.get("agent_mana", 0),
        "hand_size": len(raw.get("agent_hand", []))
    }
    log_trace(msg.sender, "game_state", msg.task, summary)
    return {"status": "success", "summary": summary}

# 2. Opponent Agent App (:8103)
app_opponent = FastAPI()
@app_opponent.post("/message")
async def handle_opponent(msg: A2AMessage):
    summary = msg.payload.get("summary", {})
    opp_life = msg.payload.get("raw_state", {}).get("opponent_life", 20)
    archetype = "aggro" if opp_life > 10 else "vulnerable_control"
    profile = {"archetype": archetype, "threat": "high" if opp_life > 15 else "low"}
    log_trace(msg.sender, "opponent", msg.task, profile)
    return {"status": "success", "profile": profile}

# 3. Strategy Agent App (:8102)
app_strategy = FastAPI()
@app_strategy.post("/message")
async def handle_strategy(msg: A2AMessage):
    opp_life = msg.payload.get("raw_state", {}).get("opponent_life", 20)
    plan = "Prioritize direct damage burn" if opp_life <= 6 else "Curve out lands and creatures"
    log_trace(msg.sender, "strategy", msg.task, {"plan": plan})
    return {"status": "success", "strategic_plan": plan}

# 4. Decision Agent App (:8104)
app_decision = FastAPI()
@app_decision.post("/message")
async def handle_decision(msg: A2AMessage):
    legal = msg.payload.get("legal_actions", [])
    casts = [a for a in legal if a["action"] == "cast_spell"]
    attacks = [a for a in legal if a["action"] == "attack"]
    lands = [a for a in legal if a["action"] == "play_land"]

    if casts: chosen = casts[0]
    elif attacks: chosen = attacks[0]
    elif lands: chosen = lands[0]
    else: chosen = {"action": "pass_turn"}

    log_trace(msg.sender, "decision", msg.task, {"chosen_action": chosen, "weights": {"RL": 0.45, "TR": 0.25, "Heuristic": 0.30}})
    return {"status": "success", "chosen_action": chosen}

# 5. Explanation Agent App (:8105)
app_explanation = FastAPI()
@app_explanation.post("/message")
async def handle_explanation(msg: A2AMessage):
    action = msg.payload.get("chosen_action", {})
    plan = msg.payload.get("strategic_plan", "")
    summary = msg.payload.get("summary", {})
    name = action.get("card", action.get("creature", "turn"))
    expl = (
        f"The agent executed '{action.get('action')}' [{name}] to fulfill plan '{plan}'. "
        f"Current life differential is {summary.get('life_diff', 0)} with {summary.get('mana', 0)} available mana."
    )
    log_trace(msg.sender, "explanation", msg.task, {"explanation": expl})
    return {"status": "success", "explanation": expl}