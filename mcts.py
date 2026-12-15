import math

import numpy as np
import torch

from network import state_to_tensor
from move_translator import move_to_action_index, POLICY_DIM

# Value convention used throughout this file:
#   node.W / node.Q are from the perspective of the player who made the move
#   leading INTO that node (i.e. the player to move at the parent). A parent
#   therefore simply picks the child with the highest Q + U.
#   The network's value output is from the perspective of the side to move.

VIRTUAL_LOSS = 1.0


class Node:
    __slots__ = ("parent", "children", "N", "W", "P")

    def __init__(self, parent=None, prior_p=1.0):
        self.parent = parent
        self.children = {}
        self.N = 0      # visit count
        self.W = 0.0    # total value
        self.P = prior_p  # prior probability

    @property
    def Q(self):
        return self.W / self.N if self.N > 0 else 0.0

    def expand(self, priors):
        """Create children from a {move: prior} dict."""
        for move, p in priors.items():
            if move not in self.children:
                self.children[move] = Node(parent=self, prior_p=p)

    def select_child(self, c_puct):
        """Select the child with the highest PUCT score."""
        sqrt_n = math.sqrt(max(1, self.N))
        best_score = -float("inf")
        best_action, best_child = None, None
        for action, child in self.children.items():
            score = child.Q + c_puct * child.P * sqrt_n / (1 + child.N)
            if score > best_score:
                best_score = score
                best_action, best_child = action, child
        return best_action, best_child

    def is_leaf(self):
        return len(self.children) == 0


def _apply_virtual_loss(path):
    for n in path:
        n.N += VIRTUAL_LOSS
        n.W -= VIRTUAL_LOSS


def _revert_virtual_loss(path):
    for n in path:
        n.N -= VIRTUAL_LOSS
        n.W += VIRTUAL_LOSS


def _backpropagate(path, value):
    """`value` is from the perspective of the side to move at the leaf (path[-1])."""
    v = -value  # the leaf's W is stored from the perspective of the player who moved into it
    for n in reversed(path):
        n.N += 1
        n.W += v
        v = -v


def _terminal_value(board):
    """Value of a finished position from the perspective of the side to move, or None."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    # The side to move in a decisive final position is always the side that lost.
    return 1.0 if outcome.winner == board.turn else -1.0


@torch.inference_mode()
def evaluate_boards(network, boards, device):
    """Run the network on a list of boards.

    Returns a list of (priors, value) where priors is {move: prob} over legal
    moves only and value is from the side to move's perspective.
    """
    x = torch.cat([state_to_tensor(b) for b in boards]).to(device)
    policy_logits, values = network(x)
    policy_logits = policy_logits.float().cpu()
    values = values.float().squeeze(-1).cpu().tolist()

    results = []
    for i, b in enumerate(boards):
        moves = list(b.legal_moves)
        idx = torch.tensor([move_to_action_index(m) for m in moves], dtype=torch.long)
        probs = torch.softmax(policy_logits[i, idx], dim=0).tolist()
        results.append((dict(zip(moves, probs)), values[i]))
    return results


def mcts_search(board, num_simulations, network, c_puct=1.5, temperature=1.0, device="cpu",
                add_noise=False, dirichlet_alpha=0.3, noise_eps=0.25, batch_size=8):
    """Run MCTS from `board` and return (chosen_move, policy_target).

    policy_target is the normalised root visit distribution (length POLICY_DIM).
    Leaves are evaluated in batches of up to `batch_size` using virtual loss.
    """
    network.eval()
    root = Node()

    (root_priors, _), = evaluate_boards(network, [board], device)
    if add_noise and len(root_priors) > 0:
        noise = np.random.dirichlet([dirichlet_alpha] * len(root_priors))
        root_priors = {m: (1 - noise_eps) * p + noise_eps * n
                       for (m, p), n in zip(root_priors.items(), noise)}
    root.expand(root_priors)

    sims_done = 0
    while sims_done < num_simulations:
        pending = []  # (path, board)
        pending_leaves = set()
        target = min(batch_size, num_simulations - sims_done)

        while len(pending) < target:
            node = root
            path = [root]
            sim_board = board.copy()  # keep the move stack for repetition detection
            while not node.is_leaf():
                action, node = node.select_child(c_puct)
                sim_board.push(action)
                path.append(node)

            tv = _terminal_value(sim_board)
            if tv is not None:
                _backpropagate(path, tv)
                sims_done += 1
                if sims_done >= num_simulations:
                    break
                continue

            if id(node) in pending_leaves:
                # Collision: this leaf is already queued in this batch. Evaluate what we have.
                break
            pending_leaves.add(id(node))
            _apply_virtual_loss(path)
            pending.append((path, sim_board))

        if not pending:
            continue

        evals = evaluate_boards(network, [b for _, b in pending], device)
        for (path, _), (priors, value) in zip(pending, evals):
            _revert_virtual_loss(path)
            path[-1].expand(priors)
            _backpropagate(path, value)
            sims_done += 1

    moves = list(root.children.keys())
    policy_target = torch.zeros(POLICY_DIM)
    if not moves:
        return list(board.legal_moves)[0], policy_target

    visit_counts = torch.tensor([root.children[m].N for m in moves], dtype=torch.float64)
    for m, n in zip(moves, visit_counts.tolist()):
        policy_target[move_to_action_index(m)] = n
    total = policy_target.sum()
    if total > 0:
        policy_target /= total
    else:
        for m in moves:
            policy_target[move_to_action_index(m)] = 1.0 / len(moves)

    if temperature == 0 or visit_counts.sum() == 0:
        action_idx = int(torch.argmax(visit_counts))
    else:
        # Normalise by the max first so that small temperatures cannot overflow.
        dist = (visit_counts / visit_counts.max()) ** (1.0 / temperature)
        dist /= dist.sum()
        action_idx = int(torch.multinomial(dist, 1))

    return moves[action_idx], policy_target
