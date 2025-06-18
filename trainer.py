import torch
import torch.optim as optim
import torch.nn.functional as F

class Trainer:
    def __init__(self, network, learning_rate=0.001, device='cpu'):
        self.network = network
        self.optimizer = optim.Adam(network.parameters(), lr=learning_rate)
        self.device = device # Store the device

    def train_step(self, replay_buffer, batch_size):
        if len(replay_buffer) < batch_size:
            return None

        self.network.train()

        states, target_policies, target_values = replay_buffer.sample(batch_size)

        states = states.to(self.device)
        target_policies = target_policies.to(self.device)
        target_values = target_values.to(self.device)

        pred_policies, pred_values = self.network(states)

        policy_loss = F.cross_entropy(pred_policies, target_policies)
        value_loss = F.mse_loss(pred_values.squeeze(), target_values.squeeze())
        total_loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item()