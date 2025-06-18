import numpy as np
import math
import torch
from network import state_to_tensor
from move_translator import move_to_action_index, POLICY_DIM

class Node:
    def __init__(self, parent=None, prior_p=1.0):
        self.parent = parent
        self.children = {}
        self.N = 0 #visit count
        self.W = 0 #total value
        self.Q = 0 # mean value
        self.P = prior_p # prior probability

    def expand(self, legal_moves, policy_output):
        """Expand the node by creating children for all legal moves."""
        for move in legal_moves:
            try:
                action_index = move_to_action_index(move)
            except ValueError:
                continue
            prior_p = policy_output[action_index]
            if move not in self.children:
                self.children[move] = Node(parent=self, prior_p=prior_p)

    def select_child(self, c_puct):
        """Select the child with the highest PUCT value."""
        best_score = -float('inf')
        best_action = None
        best_child = None

        for action, child in self.children.items():
            score = child.Q + c_puct * child.P * (math.sqrt(self.N) / (1 + child.N))
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        return best_action, best_child

    def backpropagate(self, value):
        """Update the value of nodes from this node to the root."""
        self.N += 1
        self.W += value
        self.Q = self.W / self.N
        if self.parent:
            # The value for the parent should be from the parent's perspective.
            # Since board state flips turns, we negate the value.
            self.parent.backpropagate(-value)

    def is_leaf(self):
        return len(self.children) == 0


def mcts_search(board, num_simulations, network, c_puct=1.0, temperature=1.0, device='cpu'):
    root = Node()
    with torch.no_grad():
        # Initial expansion of the root node
        input_tensor = state_to_tensor(board).to(device)
        policy_logits, _ = network(input_tensor)

        # Mask illegal moves
        legal_moves = list(board.legal_moves)
        legal_move_indices = []
        for move in legal_moves:
            try:
                legal_move_indices.append(move_to_action_index(move))
            except ValueError:
                continue

        mask = torch.ones_like(policy_logits) * -1e9
        mask[:, legal_move_indices] = 0
        policy_logits += mask

        policy_probs = torch.softmax(policy_logits.squeeze(0), dim=0).cpu().numpy()
        root.expand(legal_moves, policy_probs)

        for _ in range(num_simulations):
            node = root
            sim_board = board.copy()

            # Selection
            while not node.is_leaf():
                action, node = node.select_child(c_puct)
                sim_board.push(action)

            # Expansion & Evaluation
            value = 0.0
            if sim_board.is_game_over():
                outcome = sim_board.outcome()
                if outcome:
                    if outcome.winner is None:  # Draw
                        value = 0.0
                    else:  # Win/Loss
                        # Value is from the perspective of the player whose turn it *would* be
                        # If White won, and it's Black's turn, value is -1.
                        value = 1.0 if outcome.winner != sim_board.turn else -1.0
            else:
                input_tensor = state_to_tensor(sim_board).to(device)
                policy_logits, value_tensor = network(input_tensor)
                value = value_tensor.item()
                legal_moves_leaf = list(sim_board.legal_moves)
                legal_move_indices_leaf = []
                for move in legal_moves_leaf:
                    try:
                        legal_move_indices_leaf.append(move_to_action_index(move))
                    except ValueError:
                        continue

                mask_leaf = torch.ones_like(policy_logits) * -1e9
                mask_leaf[:, legal_move_indices_leaf] = 0
                policy_logits += mask_leaf

                policy_probs = torch.softmax(policy_logits.squeeze(0), dim=0).cpu().numpy()
                node.expand(legal_moves_leaf, policy_probs)

            node.backpropagate(-value)

    policy_target = torch.zeros(POLICY_DIM)
    if root.children:
        for move, child in root.children.items():
            try:
                action_index = move_to_action_index(move)
                policy_target[action_index] = child.N
            except ValueError:
                continue

        if torch.sum(policy_target) > 0:
            policy_target /= torch.sum(policy_target)

        visit_counts = torch.tensor([child.N for child in root.children.values()], dtype=torch.float)
        moves = list(root.children.keys())

        if temperature == 0:
            action_idx = torch.argmax(visit_counts)
        else:
            dist = torch.pow(visit_counts, 1 / temperature)
            dist /= torch.sum(dist)
            action_idx = torch.multinomial(dist, 1).item()

        chosen_move = moves[action_idx]
        return chosen_move, policy_target
    else:
        return list(board.legal_moves)[0], policy_target


