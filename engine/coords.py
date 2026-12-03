"""Coordinate helpers for the 5x5 UNITE! board using A1-E5 labels."""

from __future__ import annotations

BOARD_SIZE = 5
COLS = "ABCDE"


def in_bounds(x: int, y: int) -> bool:
    """Return True if (x, y) is within the 5x5 board."""
    return 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE


def to_label(x: int, y: int) -> str:
    """Convert (x, y) board coordinates to A1-E5 label (column A-E, row 1-5)."""
    if not in_bounds(x, y):
        raise ValueError(f"Coordinates out of bounds: ({x}, {y})")
    return f"{COLS[x]}{y + 1}"


def parse_label(label: str) -> tuple[int, int]:
    """Parse an A1-E5 coordinate string (case-insensitive) into (x, y)."""
    if not isinstance(label, str):
        raise ValueError(f"Invalid cell label type: {type(label).__name__}")
    s = label.strip().upper()
    if len(s) != 2 or s[0] not in COLS or s[1] not in "12345":
        raise ValueError(f"Invalid cell label '{label}'; expected A1..E5")
    x = COLS.index(s[0])
    y = int(s[1]) - 1
    return (x, y)


def coerce_pos(pos: str | tuple[int, int]) -> tuple[int, int]:
    """Convert a string label or (x, y) tuple into validated (x, y) coordinates."""
    if isinstance(pos, str):
        return parse_label(pos)
    if isinstance(pos, tuple) and len(pos) == 2:
        x, y = int(pos[0]), int(pos[1])
        if not in_bounds(x, y):
            raise ValueError(f"Coordinates out of bounds: ({x}, {y})")
        return (x, y)
    raise ValueError(f"Invalid position: {pos!r}")


def neighbors4(x: int, y: int) -> list[tuple[int, int]]:
    """Return in-bounds 4-directional neighbors (left, right, up, down)."""
    result: list[tuple[int, int]] = []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = x + dx, y + dy
        if in_bounds(nx, ny):
            result.append((nx, ny))
    return result


def is_adjacent4(p1: tuple[int, int], p2: tuple[int, int]) -> bool:
    """Return True if two board coordinates are orthogonally adjacent."""
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) == 1


def area3x3(x: int, y: int) -> list[tuple[int, int]]:
    """Return all in-bounds coordinates in the 3x3 region centered at (x, y)."""
    cells: list[tuple[int, int]] = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = x + dx, y + dy
            if in_bounds(nx, ny):
                cells.append((nx, ny))
    return cells
