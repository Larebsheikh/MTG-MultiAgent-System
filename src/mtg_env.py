import random
from typing import Dict, Any, Tuple

class SimpleMTGEnv:
    def __init__(self, mcp_server):
        self.mcp = mcp_server
        self.deck_pool = ["Mountain", "Shock", "Goblin Guide", "Lightning Bolt", "Forest", "Monastery Swiftspear", "Lava Spike"]
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.agent_life = 20
        self.opponent_life = 20
        self.agent_mana = 1
        self.turn = 1
        self.agent_hand = ["Mountain", "Shock", "Goblin Guide", "Lightning Bolt", "Forest"]
        self.agent_board = []
        self.opponent_board = []
        self.game_over = False
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "agent_life": self.agent_life,
            "opponent_life": self.opponent_life,
            "agent_mana": self.agent_mana,
            "agent_hand": self.agent_hand.copy(),
            "agent_board": self.agent_board,
            "opponent_board": self.opponent_board,
            "game_over": self.game_over
        }

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool]:
        reward = 0.0
        act_type = action.get("action")

        if act_type == "play_land":
            card = action.get("card")
            if card in self.agent_hand:
                self.agent_hand.remove(card)
                self.agent_mana += 1
                reward += 0.5

        elif act_type == "cast_spell":
            card = action.get("card")
            cost = action.get("cost", 1)
            if card in self.agent_hand and self.agent_mana >= cost:
                self.agent_hand.remove(card)
                self.agent_mana -= cost
                if card in ["Shock", "Lightning Bolt", "Lava Spike"]:
                    dmg = 3 if card in ["Lightning Bolt", "Lava Spike"] else 2
                    self.opponent_life -= dmg
                    reward += 1.2 * dmg
                else:
                    self.agent_board.append({"name": card, "power": 2, "tapped": False})
                    reward += 0.8

        elif act_type == "attack":
            for c in self.agent_board:
                if not c.get("tapped", False):
                    dmg = c.get("power", 2)
                    self.opponent_life -= dmg
                    c["tapped"] = True
                    reward += 1.5 * dmg

        if self.opponent_life <= 0:
            self.game_over = True
            reward += 15.0
            return self.get_state(), reward, True

        if act_type == "pass_turn" or not self.agent_hand:
            self.turn += 1
            self.agent_mana = min(10, self.turn)
            for c in self.agent_board:
                c["tapped"] = False
            self.agent_hand.append(random.choice(self.deck_pool))
            self.agent_life -= random.choice([0, 1, 2, 3])
            if self.agent_life <= 0:
                self.game_over = True
                reward -= 10.0

        return self.get_state(), reward, self.game_over