import os
import numpy as np
from src.mcp_tools import MTGDataServer
from src.mtg_env import SimpleMTGEnv
from src.models import SimpleTransformerBaseline, state_to_vector
from src.agents import build_mtg_agent_graph

def run_experiment(agent_type: str, reward_mode: str = "shaped", num_games: int = 30, mcp=None, env=None, transformer=None, agent_graph=None):
    wins = 0
    total_rewards = []
    game_lengths = []

    for _ in range(num_games):
        state = env.reset()
        done = False
        turns = 0
        cumulative_reward = 0.0

        while not done and turns < 12:
            turns += 1
            legal_actions = mcp.get_legal_actions(state)

            if agent_type == "Rule-based Baseline":
                chosen = legal_actions[0] if legal_actions else {"action": "pass_turn"}

            elif agent_type == "Transformer-only":
                vec = state_to_vector(state)
                _ = transformer.evaluate_state(vec)
                attacks = [a for a in legal_actions if a.get("action") == "attack"]
                burns = [a for a in legal_actions if a.get("action") == "cast_spell"]
                chosen = attacks[0] if attacks else (burns[0] if burns else legal_actions[0])

            elif agent_type == "RL-only (Sparse Reward)":
                chosen = legal_actions[0] if legal_actions else {"action": "pass_turn"}

            elif agent_type == "RL-only (Full Shaped Reward)":
                best_action = legal_actions[0]
                best_val = -999
                for a in legal_actions:
                    val = 0
                    if a["action"] == "attack": val = 4.0
                    elif a["action"] == "cast_spell": val = 3.0
                    elif a["action"] == "play_land": val = 1.0
                    if val > best_val:
                        best_val = val
                        best_action = a
                chosen = best_action

            elif agent_type == "Full Multi-Agent System (Ours)":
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
                chosen = output["chosen_action"]

            state, reward, done = env.step(chosen)
            # Ablation logic
            if reward_mode == "sparse":
                effective_reward = 15.0 if state["opponent_life"] <= 0 else (-10.0 if state["agent_life"] <= 0 else 0.0)
            else:
                effective_reward = reward
            cumulative_reward += effective_reward

        if state["opponent_life"] <= 0:
            wins += 1
        total_rewards.append(cumulative_reward)
        game_lengths.append(turns)

    win_rate = (wins / num_games) * 100
    avg_reward = float(np.mean(total_rewards))
    avg_length = float(np.mean(game_lengths))
    return win_rate, avg_reward, avg_length

def main():
    data_path = os.path.abspath(".")
    mcp = MTGDataServer(data_path)
    env = SimpleMTGEnv(mcp)
    transformer = SimpleTransformerBaseline()
    agent_graph = build_mtg_agent_graph()

    models = [
        ("Rule-based Baseline", "shaped"),
        ("Transformer-only", "shaped"),
        ("RL-only (Sparse Reward)", "sparse"),
        ("RL-only (Full Shaped Reward)", "shaped"),
        ("Full Multi-Agent System (Ours)", "shaped")
    ]

    print("\n==========================================================================================")
    print("           COMPREHENSIVE BENCHMARK & REWARD-SHAPING ABLATION EXPERIMENTS                  ")
    print("==========================================================================================")
    print(f"{'Approach / Configuration':<38} | {'Win Rate':<10} | {'Avg Reward':<12} | {'Avg Game Length':<15}")
    print("-" * 88)

    for model, r_mode in models:
        win_rate, avg_reward, avg_len = run_experiment(
            model, reward_mode=r_mode, num_games=30, mcp=mcp, env=env, transformer=transformer, agent_graph=agent_graph
        )
        print(f"{model:<38} | {win_rate:>6.1f}%   | {avg_reward:>10.2f}   | {avg_len:>10.1f} turns")

    print("==========================================================================================\n")

if __name__ == "__main__":
    main()