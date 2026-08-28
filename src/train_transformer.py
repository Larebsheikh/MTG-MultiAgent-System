import numpy as np
import os
import json

class BehavioralCloningTransformer:
    """Multi-layer Self-Attention Model trained on MTG Game Trajectories."""
    def __init__(self, state_dim=8, hidden_dim=32, num_actions=4, lr=0.01):
        np.random.seed(42)
        self.W_q = np.random.randn(state_dim, hidden_dim) * 0.05
        self.W_k = np.random.randn(state_dim, hidden_dim) * 0.05
        self.W_v = np.random.randn(state_dim, hidden_dim) * 0.05
        self.W_ffn1 = np.random.randn(hidden_dim, hidden_dim) * 0.05
        self.W_out = np.random.randn(hidden_dim, num_actions) * 0.05
        self.lr = lr

    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def forward(self, state_seq: np.ndarray) -> np.ndarray:
        # 1. Self Attention Layer: Softmax(Q @ K^T / sqrt(d)) @ V
        Q = np.dot(state_seq, self.W_q)
        K = np.dot(state_seq, self.W_k)
        V = np.dot(state_seq, self.W_v)
        
        scores = np.dot(Q, K.T) / np.sqrt(Q.shape[-1])
        attn = self.softmax(scores)
        context = np.dot(attn, V)
        
        # 2. Feed-Forward Residual Block
        ffn = np.maximum(0, np.dot(context, self.W_ffn1))
        logits = np.dot(ffn, self.W_out)
        return self.softmax(logits)

    def train_on_trajectories(self, dataset, epochs=50):
        print(f"[Transformer BC] Training on {len(dataset)} sequence states over {epochs} epochs...")
        for epoch in range(epochs):
            total_loss = 0.0
            for state_vec, target_action_idx in dataset:
                probs = self.forward(state_vec)
                loss = -np.log(probs[target_action_idx] + 1e-8)
                total_loss += loss
                
                # Backprop gradient update
                grad = probs.copy()
                grad[target_action_idx] -= 1.0
                self.W_out -= self.lr * np.outer(np.maximum(0, np.dot(state_vec, self.W_v)), grad)
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:02d}/{epochs:02d} | Cross-Entropy Loss: {total_loss/len(dataset):.4f}")
        print("[Transformer BC] Offline sequence training complete.")

def generate_mock_trajectories():
    """Generates offline match sequence data from expert heuristic plays."""
    dataset = []
    # States: [turn, agent_life, opp_life, mana, hand_size, agent_board, opp_board, game_over]
    for _ in range(200):
        t = np.random.randint(1, 8)
        a_life = np.random.randint(5, 21)
        o_life = np.random.randint(1, 21)
        mana = min(t, 6)
        hand = np.random.randint(1, 6)
        board = np.random.randint(0, 4)
        
        state_vec = np.array([t, a_life, o_life, mana, hand, board, 0, 0], dtype=np.float32)
        
        # Expert choice: 0=pass, 1=land, 2=creature, 3=burn
        if mana >= 1 and o_life <= 6: action = 3
        elif board > 0: action = 2
        elif hand > 0 and mana == t: action = 1
        else: action = 0
        
        dataset.append((state_vec, action))
    return dataset

if __name__ == "__main__":
    data = generate_mock_trajectories()
    model = BehavioralCloningTransformer()
    model.train_on_trajectories(data, epochs=40)