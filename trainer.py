import torch
import torch.optim as optim
import torch.nn.functional as F


class Trainer:
    def __init__(self, network, learning_rate=0.001, weight_decay=1e-4, device='cpu'):
        self.network = network
        # L2 regularisation as in AlphaZero.
        self.optimizer = optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.device = device

    def train_step(self, replay_buffer, batch_size):
        """One gradient step. Returns (total_loss, policy_loss, value_loss) or None."""
        if len(replay_buffer) < batch_size:
            return None

        self.network.train()

        states, target_policies, target_values = replay_buffer.sample(batch_size)
        states = states.to(self.device)
        target_policies = target_policies.to(self.device)
        target_values = target_values.to(self.device)

        pred_policies, pred_values = self.network(states)

        # Soft-target cross entropy against the MCTS visit distribution.
        policy_loss = F.cross_entropy(pred_policies, target_policies)
        value_loss = F.mse_loss(pred_values.view(-1), target_values.view(-1))
        total_loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item(), policy_loss.item(), value_loss.item()
