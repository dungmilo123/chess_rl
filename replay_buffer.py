import collections
import random

import torch

from move_translator import POLICY_DIM


class ReplayBuffer:
    """Stores (state, policy, value) samples in a compact form.

    A dense float32 sample is ~23 KB (18*8*8 state + 4672 policy), so 100k samples
    would need >2 GB of RAM. Here states are stored as uint8 (all planes are 0/1)
    and policies as sparse (index, prob) pairs, which is ~1.5 KB per sample.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, policy, value):
        """Saves a (state, policy, value) tuple. state: (18,8,8), policy: (POLICY_DIM,)."""
        state = state.detach().cpu().to(torch.uint8)
        policy = policy.detach().cpu().float()
        idx = torch.nonzero(policy, as_tuple=True)[0].to(torch.int16)
        probs = policy[idx.long()].clone()
        self.buffer.append((state, idx, probs, float(value)))

    def sample(self, batch_size):
        """Samples a batch of experiences from the buffer as dense float tensors."""
        batch = random.sample(self.buffer, batch_size)
        states = torch.stack([s for s, _, _, _ in batch]).float()
        policies = torch.zeros(batch_size, POLICY_DIM)
        for i, (_, idx, probs, _) in enumerate(batch):
            policies[i, idx.long()] = probs
        values = torch.tensor([[v] for _, _, _, v in batch], dtype=torch.float32)
        return states, policies, values

    def __len__(self):
        return len(self.buffer)

    # --- Persistence ---------------------------------------------------------
    def state_dict(self):
        if not self.buffer:
            return {"capacity": self.capacity, "size": 0}
        states, idxs, probs, values = zip(*self.buffer)
        return {
            "capacity": self.capacity,
            "size": len(self.buffer),
            "states": torch.stack(states),
            "policy_idx": torch.cat(idxs),
            "policy_probs": torch.cat(probs),
            "policy_lens": torch.tensor([len(i) for i in idxs], dtype=torch.int32),
            "values": torch.tensor(values, dtype=torch.float32),
        }

    def load_state_dict(self, d):
        self.buffer.clear()
        if d.get("size", 0) == 0:
            return
        lens = d["policy_lens"].tolist()
        idx_chunks = torch.split(d["policy_idx"], lens)
        prob_chunks = torch.split(d["policy_probs"], lens)
        for s, i, p, v in zip(d["states"], idx_chunks, prob_chunks, d["values"].tolist()):
            self.buffer.append((s.clone(), i.clone(), p.clone(), v))

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location="cpu"))
