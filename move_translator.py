import chess

# --- Define the move representation ---
# Total 73 planes for policy output. 8x8 for each plane.
# 56 planes for queen-like moves (rook/bishop)
# 8 planes for knight moves
# 9 planes for pawn underpromotions (to knight, bishop, rook)

# Queen-like moves (including promotions to queen)
# N, NE, E, SE, S, SW, W, NW directions
# Each direction has 7 possible move distances (1-7)
# 8 directions * 7 distances = 56 planes
QUEEN_MOVES_PLANES = 56
# Map directions (delta_rank, delta_file) to a base plane index
# (dr, df) -> base_index
DIR_MAP = {
    (1, 0): 0,   # N
    (1, 1): 1,   # NE
    (0, 1): 2,   # E
    (-1, 1): 3,  # SE
    (-1, 0): 4,  # S
    (-1, -1): 5, # SW
    (0, -1): 6,  # W
    (1, -1): 7   # NW
}

# Knight moves
# 8 possible knight moves
KNIGHT_MOVES_PLANES = 8
# Map knight move deltas to a plane index
# (dr, df) -> plane_index (from 56 to 63)
KNIGHT_MAP = {
    (2, 1): 56,
    (1, 2): 57,
    (-1, 2): 58,
    (-2, 1): 59,
    (-2, -1): 60,
    (-1, -2): 61,
    (1, -2): 62,
    (2, -1): 63
}

# Pawn underpromotions
# 3 directions (left capture, forward, right capture)
# 3 promotion pieces (Knight, Bishop, Rook)
# 3 * 3 = 9 planes
UNDERPROMOTION_PLANES = 9
# Map (promo_piece, delta_file) to a plane index (from 64 to 72)
# (piece_type, df) -> plane_index
PROMO_MAP = {
    (chess.KNIGHT, -1): 64, (chess.KNIGHT, 0): 65, (chess.KNIGHT, 1): 66,
    (chess.BISHOP, -1): 67, (chess.BISHOP, 0): 68, (chess.BISHOP, 1): 69,
    (chess.ROOK, -1): 70,   (chess.ROOK, 0): 71,   (chess.ROOK, 1): 72
}

POLICY_DIM = (QUEEN_MOVES_PLANES + KNIGHT_MOVES_PLANES + UNDERPROMOTION_PLANES) * 64 # 73 * 64 = 4672


def move_to_action_index(move: chess.Move) -> int:
    """Converts a chess.Move object to its corresponding index in the policy vector."""
    from_square = move.from_square
    to_square = move.to_square
    # --- Handle Underpromotions ---
    if move.promotion and move.promotion != chess.QUEEN:
        delta_file = chess.square_file(to_square) - chess.square_file(from_square)
        plane_index = PROMO_MAP.get((move.promotion, delta_file))
        if plane_index is not None:
            return plane_index * 64 + from_square
        else:  # Should not happen with legal moves
            raise ValueError(f"Invalid underpromotion move: {move.uci()}")

    # --- Handle Queen-like and Knight moves ---
    from_rank, from_file = chess.square_rank(from_square), chess.square_file(from_square)
    to_rank, to_file = chess.square_rank(to_square), chess.square_file(to_square)
    delta_rank, delta_file = to_rank - from_rank, to_file - from_file

    # --- Knight Moves ---
    if (delta_rank, delta_file) in KNIGHT_MAP:
        plane_index = KNIGHT_MAP[(delta_rank, delta_file)]
        return plane_index * 64 + from_square

    # --- Queen-like Moves (Rook, Bishop, Queen, Pawn pushes/captures, Queen promotions) ---
    # Determine direction and distance
    if delta_rank == 0 or delta_file == 0 or abs(delta_rank) == abs(delta_file):
        direction_rank = 1 if delta_rank > 0 else -1 if delta_rank < 0 else 0
        direction_file = 1 if delta_file > 0 else -1 if delta_file < 0 else 0
        distance = max(abs(delta_rank), abs(delta_file))

        dir_base_index = DIR_MAP.get((direction_rank, direction_file))
        if dir_base_index is not None:
            # Distance is 1-indexed, so subtract 1 for 0-indexed plane offset
            plane_index = dir_base_index * 7 + (distance - 1)
            return plane_index * 64 + from_square

    raise ValueError(f"Could not encode move: {move.uci()}")