import os
import time

import chess
import torch
from torch.utils.tensorboard import SummaryWriter

from checkpoint import build_network, find_latest_checkpoint, load_checkpoint
from network import ChessNetwork, state_to_tensor
from mcts import mcts_search
from replay_buffer import ReplayBuffer
from trainer import Trainer

# --- Hyperparameters ---
NUM_GAMES = 500
NUM_SIMULATIONS_PER_MOVE = 100
MCTS_BATCH_SIZE = 8          # leaves evaluated per network call
C_PUCT = 1.5
DIRICHLET_ALPHA = 0.3        # root exploration noise (AlphaZero uses 0.3 for chess)
DIRICHLET_EPS = 0.25
MAX_GAME_PLIES = 400         # games longer than this are adjudicated as a draw

REPLAY_BUFFER_CAPACITY = 100000
MIN_BUFFER_SIZE = 2048       # don't train until the buffer has this many positions
BATCH_SIZE = 256
SAMPLE_REUSE = 4             # on average, each new position is trained on ~this many times
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

TEMPERATURE_START = 1.0
TEMPERATURE_END = 0.1
TEMPERATURE_DECAY = 30       # plies played with TEMPERATURE_START

NUM_RES_BLOCKS = 8
NUM_FILTERS = 128

VISUALIZE_SELF_PLAY = False  # Set to True to watch the games (slows training down)
VISUALIZATION_DELAY = 0.2    # Seconds to pause between moves when visualising

# --- Save/Load Configuration ---
SAVE_INTERVAL = 10           # Save the model every 10 games
MODEL_SAVE_DIR = "models"
REPLAY_BUFFER_PATH = os.path.join(MODEL_SAVE_DIR, "replay_buffer.pt")


def play_self_play_game(net, device, game_num):
    """Play one self-play game. Returns (history, final_board, result_string).

    history is a list of (state_tensor, policy_target, side_to_move).
    """
    board = chess.Board()
    history = []

    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_GAME_PLIES:
        temp = TEMPERATURE_START if board.ply() < TEMPERATURE_DECAY else TEMPERATURE_END
        move, policy_target = mcts_search(
            board=board,
            num_simulations=NUM_SIMULATIONS_PER_MOVE,
            network=net,
            c_puct=C_PUCT,
            temperature=temp,
            device=device,
            add_noise=True,
            dirichlet_alpha=DIRICHLET_ALPHA,
            noise_eps=DIRICHLET_EPS,
            batch_size=MCTS_BATCH_SIZE,
        )
        history.append((state_to_tensor(board).squeeze(0), policy_target, board.turn))
        board.push(move)

        if VISUALIZE_SELF_PLAY:
            os.system('cls' if os.name == 'nt' else 'clear')
            print(f"--- Game {game_num} | Ply {board.ply()} ---")
            print(f"AI plays: {move.uci()}")
            print(board)
            time.sleep(VISUALIZATION_DELAY)
        else:
            print(f"Game {game_num}, ply {board.ply()}: {move.uci()}   ", end='\r')

    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome else "1/2-1/2 (adjudicated)"
    return history, board, outcome, result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    writer = SummaryWriter(f"runs/chess_experiment_{int(time.time())}")

    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY)
    start_game_num = 1

    # --- LOAD LATEST CHECKPOINT (IF ANY) ---
    latest_checkpoint_path = find_latest_checkpoint(MODEL_SAVE_DIR)
    if latest_checkpoint_path:
        print(f"--- Loading checkpoint: {latest_checkpoint_path} ---")
        checkpoint = load_checkpoint(latest_checkpoint_path, device)
        net = build_network(checkpoint, device)
        trainer = Trainer(net, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, device=device)
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_game_num = checkpoint['game_num'] + 1
        if os.path.exists(REPLAY_BUFFER_PATH):
            replay_buffer.load(REPLAY_BUFFER_PATH)
            print(f"Loaded replay buffer with {len(replay_buffer)} positions")
        print(f"Resuming training from game {start_game_num}")
    else:
        print("--- No checkpoint found, starting training from scratch ---")
        net = ChessNetwork(num_res_blocks=NUM_RES_BLOCKS, num_filters=NUM_FILTERS).to(device)
        trainer = Trainer(net, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, device=device)

    last_loss = None

    # --- MAIN TRAINING LOOP ---
    for game_num in range(start_game_num, NUM_GAMES + 1):
        # 1. SELF-PLAY
        t0 = time.time()
        history, board, outcome, result = play_self_play_game(net, device, game_num)
        print(f"\nGame {game_num} finished in {time.time() - t0:.1f}s. "
              f"Plies: {board.ply()}, Result: {result}")
        writer.add_scalar('Game/Length', board.ply(), game_num)
        writer.add_scalar('Game/Decisive', float(outcome is not None and outcome.winner is not None), game_num)

        # 2. STORE GAME DATA
        winner = outcome.winner if outcome else None
        for state, policy, side_to_move in history:
            # Value target is from the perspective of the player to move in that position.
            if winner is None:
                value = 0.0
            else:
                value = 1.0 if winner == side_to_move else -1.0
            replay_buffer.push(state, policy, value)

        # 3. TRAIN NETWORK
        if len(replay_buffer) >= max(MIN_BUFFER_SIZE, BATCH_SIZE):
            num_steps = max(1, round(len(history) * SAMPLE_REUSE / BATCH_SIZE))
            totals = [0.0, 0.0, 0.0]
            for _ in range(num_steps):
                losses = trainer.train_step(replay_buffer, BATCH_SIZE)
                totals = [a + b for a, b in zip(totals, losses)]
            total, pol, val = (x / num_steps for x in totals)
            last_loss = total
            print(f"Trained {num_steps} steps | loss {total:.4f} (policy {pol:.4f}, value {val:.4f})")
            writer.add_scalar('Loss/total', total, game_num)
            writer.add_scalar('Loss/policy', pol, game_num)
            writer.add_scalar('Loss/value', val, game_num)
        else:
            print(f"Buffer {len(replay_buffer)}/{MIN_BUFFER_SIZE} positions, not training yet")

        # 4. SAVE MODEL CHECKPOINT (+ replay buffer, so resuming does not lose data)
        if game_num % SAVE_INTERVAL == 0 or game_num == NUM_GAMES:
            save_path = os.path.join(MODEL_SAVE_DIR, f"checkpoint_game_{game_num}.pth")
            torch.save({
                'game_num': game_num,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'loss': last_loss if last_loss is not None else -1,
                'config': {'num_res_blocks': net.num_res_blocks, 'num_filters': net.num_filters},
            }, save_path)
            tmp_path = REPLAY_BUFFER_PATH + ".tmp"
            replay_buffer.save(tmp_path)
            os.replace(tmp_path, REPLAY_BUFFER_PATH)
            print(f"--- Checkpoint saved to {save_path} (buffer: {len(replay_buffer)} positions) ---")

    writer.close()
    print("\n--- Training complete ---")


if __name__ == "__main__":
    main()
