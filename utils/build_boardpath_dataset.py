"""
BoardPath Dataset Builder

Generates training data for BDH on a pathfinding task.
Each sample is a board with walls, start, end, and the model must predict the path.
"""

import torch
from torch.utils.data import Dataset, TensorDataset
from typing import Tuple
from dataclasses import dataclass
import random
from collections import deque

# Vocabulary
FLOOR = 0
WALL = 1
START = 2
END = 3
PATH = 4

def get_vocab_cnt() -> int:
    """Return vocabulary size."""
    return 5


@dataclass
class BoardPathParameters:
    """Parameters for boardpath dataset generation."""
    board_size: int
    train_count: int
    val_count: int
    wall_prob: float


def boardpath_summary(params: BoardPathParameters) -> None:
    """Print dataset parameters."""
    print("BoardPath Parameters:")
    print("-" * 31)
    print(f"{'board_size':<20} {params.board_size:>10}")
    print(f"{'train_count':<20} {params.train_count:>10}")
    print(f"{'val_count':<20} {params.val_count:>10}")
    print(f"{'wall_prob':<20} {params.wall_prob:>10}")
    print()


def generate_board(size: int, max_wall_prob: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a random board with a solvable path.
    
    Args:
        size: Board dimension (size x size)
        max_wall_prob: Maximum probability of walls
        
    Returns:
        input_board: Board with start, end, walls, floor
        target_board: Board with path marked
    """
    while True:
        # Random wall probability for this board
        wall_prob = random.uniform(0.1, max_wall_prob)
        
        # Initialize board
        board = torch.zeros((size, size), dtype=torch.long)
        
        # Add walls
        for i in range(size):
            for j in range(size):
                if random.random() < wall_prob:
                    board[i, j] = WALL
        
        # Random start and end positions (not on walls)
        empty_cells = [(i, j) for i in range(size) for j in range(size) if board[i, j] == FLOOR]
        
        if len(empty_cells) < 2:
            continue
        
        start_pos, end_pos = random.sample(empty_cells, 2)
        board[start_pos] = START
        board[end_pos] = END
        
        # Find path using BFS
        path = find_path(board, start_pos, end_pos, size)
        
        if path is not None:
            # Create target board with path
            target = board.clone()
            for pos in path:
                if target[pos] == FLOOR:
                    target[pos] = PATH
            
            return board, target


def find_path(board: torch.Tensor, start: Tuple[int, int], end: Tuple[int, int], size: int):
    """
    Find shortest path using BFS.
    
    Args:
        board: The game board
        start: Starting position
        end: Ending position
        size: Board dimension
        
    Returns:
        List of positions forming the path, or None if no path exists
    """
    queue = deque([(start, [start])])
    visited = {start}
    
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
    
    while queue:
        pos, path = queue.popleft()
        
        if pos == end:
            return path
        
        for di, dj in directions:
            ni, nj = pos[0] + di, pos[1] + dj
            
            if 0 <= ni < size and 0 <= nj < size:
                if (ni, nj) not in visited and board[ni, nj] != WALL:
                    visited.add((ni, nj))
                    queue.append(((ni, nj), path + [(ni, nj)]))
    
    return None


def build_datasets(params: BoardPathParameters) -> Tuple[Dataset, Dataset]:
    """
    Build training and validation datasets.
    
    Args:
        params: Dataset parameters
        
    Returns:
        train_dataset, val_dataset
    """
    train_inputs = []
    train_targets = []
    
    for _ in range(params.train_count):
        inp, tgt = generate_board(params.board_size, params.wall_prob)
        train_inputs.append(inp.flatten())
        train_targets.append(tgt.flatten())
    
    val_inputs = []
    val_targets = []
    
    for _ in range(params.val_count):
        inp, tgt = generate_board(params.board_size, params.wall_prob)
        val_inputs.append(inp.flatten())
        val_targets.append(tgt.flatten())
    
    train_dataset = TensorDataset(
        torch.stack(train_inputs),
        torch.stack(train_targets)
    )
    
    val_dataset = TensorDataset(
        torch.stack(val_inputs),
        torch.stack(val_targets)
    )
    
    return train_dataset, val_dataset
