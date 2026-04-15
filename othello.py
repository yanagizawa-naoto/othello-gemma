"""Pure Othello game logic. No I/O, no UI."""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy

EMPTY, BLACK, WHITE = 0, 1, 2
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def initial_board() -> list[list[int]]:
    b = [[EMPTY] * 8 for _ in range(8)]
    b[3][3] = WHITE
    b[3][4] = BLACK
    b[4][3] = BLACK
    b[4][4] = WHITE
    return b


def opponent(player: int) -> int:
    return WHITE if player == BLACK else BLACK


def flips_for_move(board, row, col, player) -> list[tuple[int, int]]:
    if board[row][col] != EMPTY:
        return []
    opp = opponent(player)
    flips = []
    for dr, dc in DIRS:
        line = []
        r, c = row + dr, col + dc
        while 0 <= r < 8 and 0 <= c < 8 and board[r][c] == opp:
            line.append((r, c))
            r += dr
            c += dc
        if line and 0 <= r < 8 and 0 <= c < 8 and board[r][c] == player:
            flips.extend(line)
    return flips


def valid_moves(board, player) -> dict[tuple[int, int], list[tuple[int, int]]]:
    moves = {}
    for r in range(8):
        for c in range(8):
            f = flips_for_move(board, r, c, player)
            if f:
                moves[(r, c)] = f
    return moves


def apply_move(board, row, col, player) -> list[list[int]]:
    flips = flips_for_move(board, row, col, player)
    if not flips:
        raise ValueError(f"Illegal move {row},{col}")
    new_board = deepcopy(board)
    new_board[row][col] = player
    for r, c in flips:
        new_board[r][c] = player
    return new_board


def count_stones(board) -> tuple[int, int]:
    black = sum(row.count(BLACK) for row in board)
    white = sum(row.count(WHITE) for row in board)
    return black, white


def coord_to_notation(row: int, col: int) -> str:
    """(0,0) -> 'A1', (7,7) -> 'H8'"""
    return f"{chr(ord('A') + col)}{row + 1}"


def notation_to_coord(s: str) -> tuple[int, int] | None:
    s = s.strip().upper()
    if len(s) != 2:
        return None
    col_char, row_char = s[0], s[1]
    if not ('A' <= col_char <= 'H' and '1' <= row_char <= '8'):
        return None
    return (int(row_char) - 1, ord(col_char) - ord('A'))


def board_to_ascii(board) -> str:
    """Human/LLM readable board. Rows 1..8 top-to-bottom, columns A..H."""
    sym = {EMPTY: ".", BLACK: "B", WHITE: "W"}
    lines = ["  A B C D E F G H"]
    for r in range(8):
        cells = " ".join(sym[board[r][c]] for c in range(8))
        lines.append(f"{r + 1} {cells}")
    return "\n".join(lines)


@dataclass
class GameState:
    board: list[list[int]] = field(default_factory=initial_board)
    turn: int = BLACK
    history: list[dict] = field(default_factory=list)
    passes_in_a_row: int = 0

    @property
    def is_over(self) -> bool:
        return self.passes_in_a_row >= 2 or all(
            cell != EMPTY for row in self.board for cell in row
        )

    def current_valid_moves(self):
        return valid_moves(self.board, self.turn)

    def play(self, row: int, col: int, reasoning: str = "", raw_text: str = "",
             comment: str = "", retries: int = 0, forced_fallback: bool = False) -> None:
        self.board = apply_move(self.board, row, col, self.turn)
        self.history.append({
            "player": self.turn,
            "move": coord_to_notation(row, col),
            "reasoning": reasoning,
            "comment": comment,
            "raw_text": raw_text,
            "board_after": deepcopy(self.board),
            "retries": retries,
            "forced_fallback": forced_fallback,
        })
        self.turn = opponent(self.turn)
        self.passes_in_a_row = 0

    def pass_turn(self, reasoning: str = "", raw_text: str = "",
                  comment: str = "", retries: int = 0, forced_fallback: bool = False) -> None:
        self.history.append({
            "player": self.turn,
            "move": "PASS",
            "reasoning": reasoning,
            "comment": comment,
            "raw_text": raw_text,
            "board_after": deepcopy(self.board),
            "retries": retries,
            "forced_fallback": forced_fallback,
        })
        self.turn = opponent(self.turn)
        self.passes_in_a_row += 1

    def winner(self) -> int | None:
        if not self.is_over:
            return None
        b, w = count_stones(self.board)
        if b > w:
            return BLACK
        if w > b:
            return WHITE
        return 0  # draw
