import json
import os
import time
from typing import List, Dict, Any, Optional

class MTGDataServer:
    def __init__(self, base_data_path: str):
        self.base_data_path = base_data_path
        self.all_cards_path = os.path.join(base_data_path, "AllCards.json")
        self.decks_dir = os.path.join(base_data_path, "AllDeckFiles")
        self.game_history: List[Dict[str, Any]] = []
        self.state_registry: Dict[str, Any] = {}
        
        print(f"[MCP Server :9000] Initializing knowledge base from {self.all_cards_path}...")
        with open(self.all_cards_path, "r", encoding="utf-8") as f:
            self.cards_data = json.load(f)
        print(f"[MCP Server :9000] Successfully loaded {len(self.cards_data)} cards.")

    # Tool 1: get_card_information
    def get_card_information(self, card_name: str) -> Dict[str, Any]:
        card = self.cards_data.get(card_name)
        if not card:
            for name, details in self.cards_data.items():
                if name.lower() == card_name.lower():
                    card = details
                    break
        if not card:
            return {"error": f"Card '{card_name}' not found."}
        return {
            "name": card.get("name"),
            "manaCost": card.get("manaCost", ""),
            "cmc": card.get("convertedManaCost", 0.0),
            "colors": card.get("colors", []),
            "types": card.get("types", []),
            "power": card.get("power"),
            "toughness": card.get("toughness"),
            "text": card.get("text", "")
        }

    # Tool 2: search_cards
    def search_cards(self, query: str, card_type: Optional[str] = None, max_cmc: Optional[float] = None, limit: int = 5) -> List[Dict[str, Any]]:
        results = []
        q = query.lower()
        for name, details in self.cards_data.items():
            if q in name.lower() or q in details.get("text", "").lower():
                if card_type and card_type.lower() not in [t.lower() for t in details.get("types", [])]:
                    continue
                if max_cmc is not None and details.get("convertedManaCost", 0.0) > max_cmc:
                    continue
                results.append({"name": name, "cmc": details.get("convertedManaCost", 0.0), "types": details.get("types", [])})
                if len(results) >= limit:
                    break
        return results

    # Tool 3: get_game_state
    def get_game_state(self, env_id: str = "live") -> Dict[str, Any]:
        return self.state_registry.get(env_id, {"status": "empty", "env_id": env_id})

    # Tool 4: get_legal_actions
    def get_legal_actions(self, game_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        legal_actions = []
        mana_pool = game_state.get("agent_mana", 0)
        hand = game_state.get("agent_hand", [])
        creatures = game_state.get("agent_board", [])

        for card_name in hand:
            info = self.get_card_information(card_name)
            cmc = info.get("cmc", 0)
            if "Land" in info.get("types", []):
                legal_actions.append({"action": "play_land", "card": card_name, "cost": 0})
            elif cmc <= mana_pool:
                legal_actions.append({"action": "cast_spell", "card": card_name, "cost": cmc})

        for c in creatures:
            if not c.get("tapped", False):
                legal_actions.append({"action": "attack", "creature": c.get("name"), "power": c.get("power", 2)})

        legal_actions.append({"action": "pass_turn"})
        return legal_actions

    # Tool 5: analyze_deck
    def analyze_deck(self, deck_filename: str) -> Dict[str, Any]:
        if not deck_filename.endswith(".json"):
            deck_filename += ".json"
        path = os.path.join(self.decks_dir, deck_filename)
        if not os.path.exists(path):
            return {"error": f"Deck {deck_filename} not found."}
        with open(path, "r", encoding="utf-8") as f:
            deck = json.load(f)
        return {"deck_name": deck.get("name", deck_filename), "cards_count": len(deck.get("cards", []))}

    # Tool 6: calculate_card_statistics
    def calculate_card_statistics(self, card_names: List[str]) -> Dict[str, Any]:
        cmcs = [self.get_card_information(c).get("cmc", 0) for c in card_names if "error" not in self.get_card_information(c)]
        return {"count": len(card_names), "avg_cmc": sum(cmcs) / max(1, len(cmcs))}

    # Tool 7: analyze_previous_games
    def analyze_previous_games(self, last_n: int = 10) -> Dict[str, Any]:
        games = self.game_history[-last_n:]
        if not games:
            return {"total_games": 0, "win_rate": 0.0}
        wins = sum(1 for g in games if g.get("winner") == "agent")
        return {"total_games": len(games), "win_rate": wins / len(games)}

    # Tool 8: retrieve_similar_game_states
    def retrieve_similar_game_states(self, current_life: int, current_mana: int) -> List[Dict[str, Any]]:
        matches = []
        for g in self.game_history[-20:]:
            matches.append({"match_id": g.get("game_id", "sim"), "similarity": 0.85})
        return matches

    # Orchestrator Registry Methods
    def push_game_state(self, env_id: str, state: Dict[str, Any]):
        self.state_registry[env_id] = state

    def record_finished_game(self, game_record: Dict[str, Any]):
        self.game_history.append(game_record)