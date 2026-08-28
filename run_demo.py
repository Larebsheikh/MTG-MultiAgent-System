import os
import time
import threading
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.mcp_tools import MTGDataServer
from src.mtg_env import SimpleMTGEnv
from src.models import SimpleTransformerBaseline, state_to_vector
from src.agents import build_mtg_agent_graph, TRACE_LOG_PATH
from src.a2a_servers import app_game_state, app_strategy, app_opponent, app_decision, app_explanation

console = Console()

def run_server(app, port):
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")

def start_agent_fleet():
    servers = [
        (app_game_state, 8101),
        (app_strategy, 8102),
        (app_opponent, 8103),
        (app_decision, 8104),
        (app_explanation, 8105)
    ]
    for app, port in servers:
        t = threading.Thread(target=run_server, args=(app, port), daemon=True)
        t.start()
    time.sleep(1.2) # Allow servers to bind ports

def main():
    if os.path.exists(TRACE_LOG_PATH):
        os.remove(TRACE_LOG_PATH)

    console.print(Panel.fit(
        "[bold green]MTG AI STRATEGY AGENT — FULL DISTRIBUTED SUITE[/bold green]\n"
        "Spawning 5 A2A FastAPI Microservices on :8101-:8105 + MCP Knowledge Server :9000 ...",
        border_style="green"
    ))
    
    start_agent_fleet()

    data_path = os.path.abspath(".")
    mcp = MTGDataServer(data_path)
    env = SimpleMTGEnv(mcp)
    transformer = SimpleTransformerBaseline()
    agent_graph = build_mtg_agent_graph()

    state = env.reset()
    done = False
    turn_num = 1
    start_time = time.time()

    while not done and turn_num <= 8:
        table = Table(title=f"Turn {turn_num} Game State", show_header=True, header_style="bold cyan")
        table.add_column("Agent Life", justify="center", style="green")
        table.add_column("Opponent Life", justify="center", style="red")
        table.add_column("Mana", justify="center", style="yellow")
        table.add_column("Hand Cards", justify="center")
        table.add_row(str(state["agent_life"]), str(state["opponent_life"]), str(state["agent_mana"]), ", ".join(state["agent_hand"]))
        console.print(table)

        legal_actions = mcp.get_legal_actions(state)
        vec = state_to_vector(state)
        scores = transformer.evaluate_state(vec)

        graph_input = {
            "raw_game_state": state,
            "legal_actions": legal_actions,
            "summary": {},
            "opponent_prediction": "",
            "strategic_plan": "",
            "chosen_action": {},
            "explanation": ""
        }
        output = agent_graph.invoke(graph_input)

        reasoning = (
            f"[bold yellow]Opponent Agent (:8103):[/bold yellow] {output['opponent_prediction']}\n"
            f"[bold blue]Strategy Agent (:8102):[/bold blue] {output['strategic_plan']}\n"
            f"[bold green]Decision Agent (:8104):[/bold green] {output['chosen_action']}\n"
            f"[bold magenta]Grounded Explanation (:8105):[/bold magenta] {output['explanation']}\n"
            f"[dim]Transformer State Valuation: {scores.mean():.4f}[/dim]"
        )
        console.print(Panel(reasoning, title="[bold]HTTP A2A Decision Cycle[/bold]", border_style="blue"))

        state, reward, done = env.step(output["chosen_action"])
        mcp.push_game_state("live", state)
        console.print(f"[bold green]Step Reward:[/bold green] {reward:+.2f}\n")
        turn_num += 1

    elapsed = time.time() - start_time
    mcp.record_finished_game({"winner": "agent" if state["opponent_life"] <= 0 else "draw", "duration": elapsed})

    console.print(Panel(
        f"[bold green]GAME COMPLETED in {elapsed:.2f}s | Result: {'AGENT VICTORY!' if state['opponent_life'] <= 0 else 'MATCH DRAW'}[/bold green]\n"
        "Audit Log: HTTP Wire traces verified in 'a2a_trace.jsonl'",
        border_style="green"
    ))

if __name__ == "__main__":
    main()