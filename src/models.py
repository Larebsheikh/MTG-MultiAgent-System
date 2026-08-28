import numpy as np

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

class SimpleTransformerBaseline:
    def __init__(self, input_dim=8, hidden_dim=16, num_actions=4):
        np.random.seed(42)
        self.W_q = np.random.randn(input_dim, hidden_dim) * 0.1
        self.W_k = np.random.randn(input_dim, hidden_dim) * 0.1
        self.W_v = np.random.randn(input_dim, hidden_dim) * 0.1
        self.W_out = np.random.randn(hidden_dim, num_actions) * 0.1

    def evaluate_state(self, state_vec: np.ndarray) -> np.ndarray:
        Q = np.dot(state_vec, self.W_q)
        K = np.dot(state_vec, self.W_k)
        V = np.dot(state_vec, self.W_v)
        attn = softmax(np.dot(Q, K.T) / np.sqrt(Q.shape[-1]))
        action_scores = np.dot(attn * V, self.W_out)
        return action_scores

def state_to_vector(state: dict) -> np.ndarray:
    return np.array([
        state.get("turn", 1),
        state.get("agent_life", 20),
        state.get("opponent_life", 20),
        state.get("agent_mana", 0),
        len(state.get("agent_hand", [])),
        len(state.get("agent_board", [])),
        len(state.get("opponent_board", [])),
        1.0 if state.get("game_over", False) else 0.0
    ], dtype=np.float32)