import collections
import random
import torch

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, policy, value):
        """Saves a (state, policy, value) tuple."""
        state = state.detach().cpu()
        policy = policy.detach().cpu()
        value = torch.tensor([value], dtype=torch.float32).cpu()
        self.buffer.append((state, policy, value))

    def sample(self, batch_size):
        """Samples a batch of experiences from the buffer."""
        batch = random.sample(self.buffer, batch_size)
        states, policies, values = zip(*batch)
        return torch.stack(states), torch.stack(policies), torch.stack(values)

    def __len__(self):
        return len(self.buffer)