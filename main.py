import chess
import torch
import os
import glob # Used to find checkpoint files
import time
from torch.utils.tensorboard import SummaryWriter

from network import ChessNetwork, state_to_tensor
from mcts import mcts_search
from replay_buffer import ReplayBuffer
from trainer import Trainer

# --- Hyperparameters ---
NUM_GAMES = 500
NUM_SIMULATIONS_PER_MOVE = 100
REPLAY_BUFFER_CAPACITY = 100000
BATCH_SIZE = 256
LEARNING_RATE = 0.001
TEMPERATURE_START = 1.0
TEMPERATURE_END = 0.1
TEMPERATURE_DECAY = 30
VISUALIZE_SELF_PLAY = True # Set to True to watch the games
VISUALIZATION_DELAY = 0.2   # Seconds to pause between moves

# --- Save/Load Configuration ---
SAVE_INTERVAL = 10  # Save the model every 25 games
MODEL_SAVE_DIR = "models" # Directory to save models

# --- Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
writer = SummaryWriter(f"runs/chess_experiment_{int(time.time())}")  # TensorBoard writer for logging

# Create the directory for saving models if it doesn't exist
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# Instantiate the model and trainer
best_net = ChessNetwork(num_res_blocks=8, num_filters=128).to(device)
trainer = Trainer(best_net, learning_rate=LEARNING_RATE, device=device)
replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY)

# --- LOAD LATEST CHECKPOINT (IF ANY) ---
start_game_num = 1
checkpoint_files = glob.glob(os.path.join(MODEL_SAVE_DIR, "checkpoint_game_*.pth"))
if checkpoint_files:
    # Find the checkpoint with the highest game number
    latest_checkpoint_path = max(
        checkpoint_files,
        key=lambda f: int(f.split('_')[-1].split('.')[0])
    )
    print(f"--- Loading checkpoint: {latest_checkpoint_path} ---")
    # Load the checkpoint dictionary, ensuring it's loaded to the correct device
    checkpoint = torch.load(latest_checkpoint_path, map_location=device)

    best_net.load_state_dict(checkpoint['model_state_dict'])
    trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_game_num = checkpoint['game_num'] + 1

    print(f"Resuming training from game {start_game_num}")
else:
    print("--- No checkpoint found, starting training from scratch ---")


# --- MAIN TRAINING LOOP ---
for game_num in range(start_game_num, NUM_GAMES + 1):
    board = chess.Board()
    game_history = []
    move_count = 0

    # 1. SELF-PLAY
    while not board.is_game_over():
        temp = TEMPERATURE_START if move_count < TEMPERATURE_DECAY else TEMPERATURE_END

        # Set network to evaluation mode for inference
        best_net.eval()

        move, policy_target = mcts_search(
            board=board.copy(),
            num_simulations=NUM_SIMULATIONS_PER_MOVE,
            network=best_net,
            c_puct=1.0,
            temperature=temp,
            device=device
        )
        if VISUALIZE_SELF_PLAY:
            os.system('cls' if os.name == 'nt' else 'clear')  # Clear console
            print(f"--- Game {game_num} | Move {move_count + 1} ---")
            print(f"AI plays: {move.uci()}")
            print(board)
            print(f"\nResult so far: *")  # The '*' means ongoing
            time.sleep(VISUALIZATION_DELAY)

        game_history.append((state_to_tensor(board).squeeze(0), policy_target))
        board.push(move)
        move_count += 1
        print(f"Game {game_num}, Move {move_count}: {move.uci()}", end='\r')
        writer.add_scalar('Game/Length', move_count, game_num)

    if VISUALIZE_SELF_PLAY:
        os.system('cls' if os.name == 'nt' else 'clear')
        print(f"--- Game {game_num} | FINAL ---")
        print(board)
        print(f"\nResult: {board.result()}")
        time.sleep(2)  # Pause on the final screen
    print(f"\nGame {game_num} finished. Result: {board.result()}")

    # 2. STORE GAME DATA
    outcome = board.outcome()
    final_value = 0.0
    # Determine the final value from White's perspective
    if outcome:
        if outcome.winner is chess.WHITE:
            final_value = 1.0
        elif outcome.winner is chess.BLACK:
            final_value = -1.0

    # Backpropagate the final game result to all states in the game history
    for i, (state, policy) in enumerate(game_history):
        # Value is from the perspective of the player at that state
        # If it's white's turn (move `i` is 0, 2, 4...), the value is `final_value`.
        # If it's black's turn (move `i` is 1, 3, 5...), the value is `-final_value`.
        value = final_value if i % 2 == 0 else -final_value
        replay_buffer.push(state, policy, value)

    # 3. TRAIN NETWORK
    if len(replay_buffer) > BATCH_SIZE:
        print("--- Training network ---")
        # Set network to training mode
        best_net.train()
        loss = trainer.train_step(replay_buffer, BATCH_SIZE)
        if loss is not None:
            print(f"Training Loss: {loss:.4f}")
            writer.add_scalar('Loss/train', loss, game_num)

    # 4. SAVE MODEL CHECKPOINT
    if game_num % SAVE_INTERVAL == 0 or game_num == NUM_GAMES:
        save_path = os.path.join(MODEL_SAVE_DIR, f"checkpoint_game_{game_num}.pth")
        torch.save({
            'game_num': game_num,
            'model_state_dict': best_net.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'loss': loss if 'loss' in locals() and loss is not None else -1, # Save last known loss
        }, save_path)
        print(f"\n--- Checkpoint saved to {save_path} ---")

print("\n--- Training complete ---")