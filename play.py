# play.py

import chess
import torch
import os
import glob

# Make sure all your project files are accessible
from network import ChessNetwork, state_to_tensor
from mcts import mcts_search

# --- Configuration ---
MODEL_SAVE_DIR = "models"
# Number of MCTS simulations for the AI to "think" during play
# You can increase this for a stronger opponent.
NUM_SIMULATIONS_FOR_PLAY = 200  # More than training for stronger play
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_latest_model():
    """Loads the most recent model checkpoint from the MODEL_SAVE_DIR."""
    print(f"Loading model for device: {DEVICE}")

    # Instantiate the network
    # Ensure these parameters match the model you saved!
    net = ChessNetwork(num_res_blocks=8, num_filters=128).to(DEVICE)

    # Find the latest checkpoint file
    checkpoint_files = glob.glob(os.path.join(MODEL_SAVE_DIR, "checkpoint_game_*.pth"))
    if not checkpoint_files:
        print("Error: No checkpoint files found in the 'models' directory.")
        print("Please run the training script (main.py) first.")
        return None

    latest_checkpoint_path = max(
        checkpoint_files,
        key=lambda f: int(f.split('_')[-1].split('.')[0])
    )

    print(f"--- Loading checkpoint: {latest_checkpoint_path} ---")
    checkpoint = torch.load(latest_checkpoint_path, map_location=DEVICE)
    net.load_state_dict(checkpoint['model_state_dict'])

    # Set the network to evaluation mode. This is crucial!
    # It disables layers like Dropout and affects Batch Normalization.
    net.eval()

    return net


def get_human_move(board):
    """Prompts the human player for a move and validates it."""
    while True:
        try:
            move_uci = input("Enter your move in UCI format (e.g., e2e4): ").strip()
            move = chess.Move.from_uci(move_uci)
            if move in board.legal_moves:
                return move
            else:
                print("Error: That is not a legal move. Try again.")
        except ValueError:
            print("Error: Invalid format. Please use UCI format (e.g., e2e4).")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")


def play_game(network):
    """Main game loop for playing against the AI."""
    board = chess.Board()

    # Ask the user which color they want to play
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

    while not board.is_game_over():
        # Print the board from the perspective of the current player
        print("\n" + "=" * 30)
        if board.turn == chess.WHITE:
            print("--- White's Turn ---")
            print(board)
        else:
            print("--- Black's Turn ---")
            # For black, board is printed flipped which is more intuitive
            print(board.transform(chess.flip_vertical).transform(chess.flip_horizontal))

        if board.turn == human_color:
            # Human's turn
            move = get_human_move(board)
            board.push(move)
        else:
            # AI's turn
            print("AI is thinking...")
            # For inference, we want the best move, so temperature is very low (close to 0).
            # This makes the AI deterministic, always choosing the most-visited move.
            ai_move, _ = mcts_search(
                board=board.copy(),
                num_simulations=NUM_SIMULATIONS_FOR_PLAY,
                network=network,
                c_puct=1.0,  # c_puct can be kept the same
                temperature=0.0,  # Low temperature for deterministic play
                device=DEVICE
            )
            print(f"AI plays: {ai_move.uci()}")
            board.push(ai_move)

    # Game is over
    print("\n" + "=" * 30)
    print("--- GAME OVER ---")
    print(f"Result: {board.result()}")
    print("Final board position:")
    print(board)


if __name__ == "__main__":
    ai_network = load_latest_model()
    if ai_network:
        play_game(ai_network)