import glob
import os
import re

import torch

from network import ChessNetwork

DEFAULT_NUM_RES_BLOCKS = 8
DEFAULT_NUM_FILTERS = 128


def find_latest_checkpoint(model_dir):
    """Return the path of checkpoint_game_<N>.pth with the largest N, or None."""
    best_path, best_num = None, -1
    for path in glob.glob(os.path.join(model_dir, "checkpoint_game_*.pth")):
        m = re.search(r"checkpoint_game_(\d+)\.pth$", os.path.basename(path))
        if m and int(m.group(1)) > best_num:
            best_path, best_num = path, int(m.group(1))
    return best_path


def load_checkpoint(path, device):
    return torch.load(path, map_location=device)


def build_network(checkpoint=None, device="cpu"):
    """Build a ChessNetwork using the architecture stored in the checkpoint, if any."""
    cfg = (checkpoint or {}).get("config", {})
    net = ChessNetwork(
        num_res_blocks=cfg.get("num_res_blocks", DEFAULT_NUM_RES_BLOCKS),
        num_filters=cfg.get("num_filters", DEFAULT_NUM_FILTERS),
    ).to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["model_state_dict"])
    return net
