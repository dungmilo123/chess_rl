# play.py

import chess
import torch

from checkpoint import build_network, find_latest_checkpoint, load_checkpoint
from mcts import mcts_search

# --- Configuration ---
MODEL_SAVE_DIR = "models"
# Number of MCTS simulations for the AI to "think" during play.
# You can increase this for a stronger opponent.
NUM_SIMULATIONS_FOR_PLAY = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_latest_model():
    """Loads the most recent model checkpoint from the MODEL_SAVE_DIR."""
    print(f"Loading model for device: {DEVICE}")
    path = find_latest_checkpoint(MODEL_SAVE_DIR)
    if path is None:
        print(f"Error: No checkpoint files found in the '{MODEL_SAVE_DIR}' directory.")
        print("Please run the training script (main.py) first.")
        return None

    print(f"--- Loading checkpoint: {path} ---")
    net = build_network(load_checkpoint(path, DEVICE), DEVICE)
    # Evaluation mode: BatchNorm uses running statistics.
    net.eval()
    return net


def get_human_move(board):
    """Prompts the human player for a move (UCI like e2e4, or SAN like Nf3) and validates it."""
    while True:
        text = input("Enter your move (e.g. e2e4 or Nf3): ").strip()
        if not text:
            continue
        try:
            move = chess.Move.from_uci(text)
            if move in board.legal_moves:
                return move
        except ValueError:
            pass
        try:
            return board.parse_san(text)
        except ValueError:
            print("Error: That is not a legal move. Try again.")


def print_board(board, human_color):
    # Show the board from the human player's side.
    if human_color == chess.WHITE:
        print(board)
    else:
        print(board.transform(chess.flip_vertical).transform(chess.flip_horizontal))


def play_game(network):
    """Main game loop for playing against the AI."""
    board = chess.Board()

    while True:
        human_color_str = input("Do you want to play as White (w) or Black (b)? ").lower()
        if human_color_str in ['w', 'white']:
            human_color = chess.WHITE
            break
        elif human_color_str in ['b', 'black']:
            human_color = chess.BLACK
            break
        else:
            print("Invalid input. Please enter 'w' or 'b'.")

    while not board.is_game_over(claim_draw=True):
        print("\n" + "=" * 30)
        print("--- White's Turn ---" if board.turn == chess.WHITE else "--- Black's Turn ---")
        print_board(board, human_color)

        if board.turn == human_color:
            board.push(get_human_move(board))
        else:
            print("AI is thinking...")
            # Temperature 0: always play the most-visited move. No exploration noise.
            ai_move, _ = mcts_search(
                board=board,
                num_simulations=NUM_SIMULATIONS_FOR_PLAY,
                network=network,
                c_puct=1.5,
                temperature=0.0,
                device=DEVICE,
                add_noise=False,
            )
            print(f"AI plays: {board.san(ai_move)} ({ai_move.uci()})")
            board.push(ai_move)

    print("\n" + "=" * 30)
    print("--- GAME OVER ---")
    print(f"Result: {board.outcome(claim_draw=True).result()}")
    print("Final board position:")
    print_board(board, human_color)


if __name__ == "__main__":
    ai_network = load_latest_model()
    if ai_network:
        play_game(ai_network)
