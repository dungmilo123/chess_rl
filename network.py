import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def state_to_tensor(board: chess.Board)->torch.Tensor:
    """
    Converts a python-chess board object to a tensor representation.
    Shape: (18, 8, 8)
    Planes:
    - 0-5: White pieces (P, N, B, R, Q, K)
    - 6-11: Black pieces (P, N, B, R, Q, K)
    - 12: White's turn (1) or Black's turn (0)
    - 13: White King-side castling rights
    - 14: White Queen-side castling rights
    - 15: Black King-side castling rights
    - 16: Black Queen-side castling rights
    - 17: En passant square
    """
    tensor = np.zeros((18,8,8), dtype=np.float32)
    #Piece planes
    for piece_type in chess.PIECE_TYPES:
        for square in board.pieces(piece_type, chess.WHITE):
            rank, file = chess.square_rank(square), chess.square_file(square)
            tensor[piece_type - 1, rank, file] = 1
        for square in board.pieces(piece_type, chess.BLACK):
            rank, file = chess.square_rank(square), chess.square_file(square)
            tensor[piece_type - 1 + 6, rank, file] = 1

    # Turn planes
    tensor[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0

    # Castling rights
    if board.has_kingside_castling_rights(chess.WHITE): tensor[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE): tensor[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK): tensor[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK): tensor[16, :, :] = 1.0

    if board.ep_square:
        rank, file = chess.square_rank(board.ep_square), chess.square_file(board.ep_square)
        tensor[17, rank, file] = 1.0

    return torch.from_numpy(tensor).unsqueeze(0)  # Add batch dimension

class ResidualBlock(nn.Module):
    def __init__(self, num_filters):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out

class ChessNetwork(nn.Module):
    def __init__(self, num_res_blocks=8, num_filters=128, num_policy_planes=73):
        super(ChessNetwork, self).__init__()
        self.num_res_blocks = num_res_blocks
        self.num_filters = num_filters
        self.num_policy_planes = num_policy_planes
        self.conv_block = nn.Sequential(
            nn.Conv2d(18, num_filters, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_filters),
            nn.ReLU()
        )

        self.res_blocks = nn.ModuleList([ResidualBlock(num_filters) for _ in range(num_res_blocks)])

        # Policy Head
        self.policy_conv = nn.Conv2d(num_filters, num_policy_planes, kernel_size=1, stride=1, bias=True)
        # The output of this will be (batch_size, 73, 8, 8)

        # Value Head
        self.value_conv = nn.Conv2d(num_filters, 32, kernel_size=1, stride=1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.conv_block(x)
        for res_block in self.res_blocks:
            x = res_block(x)
        # Policy Head
        policy_logits = self.policy_conv(x)
        policy_logits = policy_logits.reshape(-1, self.num_policy_planes * 8 * 8)

        # Value Head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.reshape(-1, 32 * 8 * 8)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy_logits, value
