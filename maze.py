"""Módulo para representar, generar y renderizar laberintos 2D usando NumPy."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
import sys
from typing import Final

import numpy as np
import numpy.typing as npt

Position = tuple[int, int]


class CellType(IntEnum):
    """Tipos de celda válidos dentro del laberinto."""

    PATH = 0
    WALL = 1
    START = 2
    EXIT = 3


ASCII_SYMBOLS: Final[dict[CellType, str]] = {
    CellType.PATH: " ",
    CellType.WALL: "#",
    CellType.START: "S",
    CellType.EXIT: "E",
}
AGENT_SYMBOL: Final[str] = "A"

_CARDINAL_DIRECTIONS: Final[tuple[Position, ...]] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)
_CARVE_DIRECTIONS: Final[tuple[Position, ...]] = (
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
)


class Maze:
    """Representación inmutable de un laberinto 2D respaldada por un ndarray de NumPy.

    Convención de valores en la matriz:
        - ``0``: Camino libre (``CellType.PATH``)
        - ``1``: Pared (``CellType.WALL``)
        - ``2``: Inicio (``CellType.START``)
        - ``3``: Salida (``CellType.EXIT``)
    """

    def __init__(self, grid: npt.ArrayLike) -> None:
        """Inicializa un laberinto validando la matriz 2D recibida."""
        validated_grid, start_pos, exit_pos = self._validate_and_copy_grid(grid)
        self._grid: np.ndarray = validated_grid
        self._start: Position = start_pos
        self._exit: Position = exit_pos

    @staticmethod
    def _validate_and_copy_grid(
        grid: npt.ArrayLike,
    ) -> tuple[np.ndarray, Position, Position]:
        """Valida estructura, tipos y celdas especiales, devolviendo una copia de solo lectura."""
        arr = np.asarray(grid)

        if arr.ndim != 2:
            raise ValueError(
                f"La matriz del laberinto debe ser 2D; se recibió ndim={arr.ndim}."
            )
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"La matriz del laberinto no puede estar vacía; shape={arr.shape}."
            )
        if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
            raise ValueError(
                f"La matriz debe contener enteros válidos (0..3); dtype={arr.dtype}."
            )

        valid_values = {int(cell) for cell in CellType}
        present_values = set(np.unique(arr).tolist())
        invalid_values = sorted(present_values - valid_values)
        if invalid_values:
            raise ValueError(
                f"La matriz contiene valores inválidos: {invalid_values}. "
                f"Valores permitidos: {sorted(valid_values)}."
            )

        starts = np.argwhere(arr == CellType.START)
        if len(starts) != 1:
            raise ValueError(
                f"El laberinto debe tener exactamente 1 celda de inicio (2); "
                f"se encontraron {len(starts)}."
            )

        exits = np.argwhere(arr == CellType.EXIT)
        if len(exits) != 1:
            raise ValueError(
                f"El laberinto debe tener exactamente 1 celda de salida (3); "
                f"se encontraron {len(exits)}."
            )

        normalized = arr.astype(np.int8, copy=True)
        normalized.flags.writeable = False

        start_pos: Position = (int(starts[0, 0]), int(starts[0, 1]))
        exit_pos: Position = (int(exits[0, 0]), int(exits[0, 1]))
        return normalized, start_pos, exit_pos

    @property
    def grid(self) -> np.ndarray:
        """Vista de solo lectura de la matriz NumPy subyacente."""
        return self._grid

    @property
    def shape(self) -> tuple[int, int]:
        """Dimensiones del laberinto como ``(height, width)``."""
        return (int(self._grid.shape[0]), int(self._grid.shape[1]))

    @property
    def height(self) -> int:
        """Número de filas del laberinto."""
        return int(self._grid.shape[0])

    @property
    def width(self) -> int:
        """Número de columnas del laberinto."""
        return int(self._grid.shape[1])

    @property
    def start(self) -> Position:
        """Coordenadas ``(fila, columna)`` de la celda de inicio."""
        return self._start

    @property
    def exit(self) -> Position:
        """Coordenadas ``(fila, columna)`` de la celda de salida."""
        return self._exit

    @classmethod
    def from_matrix(cls, matrix: npt.ArrayLike) -> Maze:
        """Crea una instancia de ``Maze`` a partir de una matriz predefinida."""
        return cls(matrix)

    @classmethod
    def generate_random(
        cls,
        height: int,
        width: int,
        seed: int | None = None,
    ) -> Maze:
        """Genera un laberinto aleatorio resoluble mediante DFS recursivo.

        Las dimensiones deben ser enteros impares mayores o iguales a 3, y no
        pueden ser ambas iguales a 3 (se requieren al menos dos celdas interiores
        para ubicar inicio y salida en posiciones distintas).
        """
        if (
            not isinstance(height, int)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or isinstance(width, bool)
        ):
            raise ValueError("Las dimensiones height y width deben ser enteros.")
        if height < 3 or width < 3:
            raise ValueError(
                f"Las dimensiones mínimas son 3x3; se recibió ({height}, {width})."
            )
        if height % 2 == 0 or width % 2 == 0:
            raise ValueError(
                "Las dimensiones height y width deben ser impares para garantizar "
                f"paredes y pasillos bien definidos; se recibió ({height}, {width})."
            )
        if height == 3 and width == 3:
            raise ValueError(
                "Un laberinto 3x3 solo tiene una celda interior; se requieren al "
                "menos dos celdas interiores para colocar inicio y salida."
            )

        grid = np.full((height, width), CellType.WALL, dtype=np.int8)
        rng = np.random.default_rng(seed)

        start: Position = (1, 1)
        farthest_cell: Position = start
        max_depth = -1

        def _carve_passages_dfs(row: int, col: int, depth: int) -> None:
            nonlocal farthest_cell, max_depth
            grid[row, col] = CellType.PATH

            # En un árbol generado por DFS, la mayor profundidad desde el inicio
            # maximiza la distancia de la salida garantizando conectividad.
            if depth > max_depth:
                max_depth = depth
                farthest_cell = (row, col)

            for idx in rng.permutation(len(_CARVE_DIRECTIONS)):
                dr, dc = _CARVE_DIRECTIONS[int(idx)]
                next_row, next_col = row + dr, col + dc
                if (
                    1 <= next_row < height - 1
                    and 1 <= next_col < width - 1
                    and grid[next_row, next_col] == CellType.WALL
                ):
                    grid[row + dr // 2, col + dc // 2] = CellType.PATH
                    _carve_passages_dfs(next_row, next_col, depth + 2)

        interior_cells = ((height - 1) // 2) * ((width - 1) // 2)
        previous_limit = sys.getrecursionlimit()
        needed_limit = interior_cells + 100
        if needed_limit > previous_limit:
            sys.setrecursionlimit(needed_limit)
        try:
            _carve_passages_dfs(start[0], start[1], 0)
        finally:
            if sys.getrecursionlimit() != previous_limit:
                sys.setrecursionlimit(previous_limit)

        grid[start] = CellType.START
        grid[farthest_cell] = CellType.EXIT
        return cls(grid)

    def is_within_bounds(self, position: Position) -> bool:
        """Indica si una posición ``(fila, columna)`` está dentro del laberinto."""
        row, col = position
        return 0 <= row < self.height and 0 <= col < self.width

    def is_walkable(self, position: Position) -> bool:
        """Indica si una posición es válida y no corresponde a una pared."""
        if not self.is_within_bounds(position):
            return False
        row, col = position
        return int(self._grid[row, col]) != CellType.WALL

    def get_neighbors(self, position: Position) -> list[Position]:
        """Devuelve las posiciones vecinas ortogonales transitables."""
        if not self.is_within_bounds(position):
            raise ValueError(
                f"Posición fuera de los límites del laberinto: {position}."
            )

        row, col = position
        neighbors: list[Position] = []
        for dr, dc in _CARDINAL_DIRECTIONS:
            candidate = (row + dr, col + dc)
            if self.is_walkable(candidate):
                neighbors.append(candidate)
        return neighbors

    def is_solvable(self) -> bool:
        """Comprueba mediante BFS si existe al menos un camino entre inicio y salida."""
        queue: deque[Position] = deque([self._start])
        visited: set[Position] = {self._start}

        while queue:
            current = queue.popleft()
            if current == self._exit:
                return True
            for neighbor in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return False

    def to_ascii(self, agent_pos: Position | None = None) -> str:
        """Genera una representación ASCII del laberinto y opcionalmente del agente."""
        if agent_pos is not None:
            if not self.is_walkable(agent_pos):
                raise ValueError(
                    f"La posición del agente {agent_pos} está fuera de límites o "
                    "sobre una pared."
                )

        rows: list[str] = []
        for r in range(self.height):
            cells: list[str] = []
            for c in range(self.width):
                if agent_pos is not None and (r, c) == agent_pos:
                    cells.append(AGENT_SYMBOL)
                else:
                    cell_type = CellType(int(self._grid[r, c]))
                    cells.append(ASCII_SYMBOLS[cell_type])
            rows.append(" ".join(cells))

        return "\n".join(rows)

    def render(self, agent_pos: Position | None = None) -> str:
        """Imprime el laberinto en consola usando caracteres ASCII y lo devuelve."""
        rendered = self.to_ascii(agent_pos=agent_pos)
        print(rendered)
        return rendered

    def __str__(self) -> str:
        return self.to_ascii()

    def __repr__(self) -> str:
        return f"Maze(shape={self.shape}, start={self._start}, exit={self._exit})"


if __name__ == "__main__":
    predefined_matrix = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 2, 0, 0, 1, 3, 1],
        [1, 1, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    predefined_maze = Maze.from_matrix(predefined_matrix)
    print("=== Laberinto predefinido ===")
    predefined_maze.render(agent_pos=(1, 3))

    random_maze = Maze.generate_random(height=11, width=15, seed=42)
    print("\n=== Laberinto aleatorio (DFS recursivo, 11x15, seed=42) ===")
    random_maze.render(agent_pos=random_maze.start)
