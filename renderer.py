"""Renderizador en tiempo real con Pygame para visualizar laberintos 2D."""

from __future__ import annotations

from typing import Final, TypeAlias

import pygame

from maze import CellType, Maze, Position

RGBColor: TypeAlias = tuple[int, int, int]

COLOR_WALL: Final[RGBColor] = (30, 34, 42)
COLOR_PATH: Final[RGBColor] = (238, 241, 246)
COLOR_START: Final[RGBColor] = (52, 132, 240)
COLOR_EXIT: Final[RGBColor] = (46, 204, 113)
COLOR_AGENT: Final[RGBColor] = (250, 204, 21)
COLOR_AGENT_BORDER: Final[RGBColor] = (161, 98, 7)
COLOR_GRID_LINE: Final[RGBColor] = (205, 212, 222)

_CELL_COLORS: Final[dict[CellType, RGBColor]] = {
    CellType.WALL: COLOR_WALL,
    CellType.PATH: COLOR_PATH,
    CellType.START: COLOR_START,
    CellType.EXIT: COLOR_EXIT,
}


class MazePygameRenderer:
    """Ventana gráfica Pygame para dibujar la cuadrícula del laberinto y al agente."""

    def __init__(
        self,
        maze: Maze,
        *,
        cell_size: int = 48,
        fps: int = 15,
        window_title: str = "RL Maze Solver",
    ) -> None:
        """Configura el renderizador con inicialización diferida de la ventana."""
        if not isinstance(maze, Maze):
            raise TypeError(
                f"maze debe ser una instancia de Maze; se recibió {type(maze).__name__}."
            )
        if not isinstance(cell_size, int) or isinstance(cell_size, bool) or cell_size < 8:
            raise ValueError(
                f"cell_size debe ser un entero >= 8; se recibió {cell_size!r}."
            )
        if not isinstance(fps, int) or isinstance(fps, bool) or fps < 1:
            raise ValueError(f"fps debe ser un entero >= 1; se recibió {fps!r}.")

        self._maze: Maze = maze
        self._cell_size: int = cell_size
        self._fps: int = fps
        self._window_title: str = window_title

        self._screen: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None
        self._should_quit: bool = False

    @property
    def cell_size(self) -> int:
        """Tamaño en píxeles del lado de cada celda."""
        return self._cell_size

    @property
    def fps(self) -> int:
        """Frecuencia objetivo de refresco en cuadros por segundo."""
        return self._fps

    @property
    def window_size(self) -> tuple[int, int]:
        """Dimensiones de la ventana en píxeles ``(ancho, alto)``."""
        return (self._maze.width * self._cell_size, self._maze.height * self._cell_size)

    @property
    def should_quit(self) -> bool:
        """Indica si el usuario cerró la ventana o pulsó ``ESC``."""
        return self._should_quit

    def _init_display(self) -> None:
        """Inicializa Pygame, la ventana de visualización y el reloj de FPS."""
        if not pygame.get_init():
            pygame.init()
        self._screen = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption(self._window_title)
        self._clock = pygame.time.Clock()

    def draw_frame(self, surface: pygame.Surface, agent_pos: Position) -> None:
        """Dibuja la cuadrícula del laberinto y el círculo amarillo del agente."""
        if not self._maze.is_within_bounds(agent_pos):
            raise ValueError(
                f"agent_pos fuera de los límites del laberinto: {agent_pos}."
            )

        size = self._cell_size
        grid = self._maze.grid

        for row in range(self._maze.height):
            y = row * size
            for col in range(self._maze.width):
                x = col * size
                cell_type = CellType(int(grid[row, col]))
                rect = pygame.Rect(x, y, size, size)
                pygame.draw.rect(surface, _CELL_COLORS[cell_type], rect)
                pygame.draw.rect(surface, COLOR_GRID_LINE, rect, width=1)

        agent_row, agent_col = agent_pos
        center = (agent_col * size + size // 2, agent_row * size + size // 2)
        radius = max(4, int(size * 0.34))
        pygame.draw.circle(surface, COLOR_AGENT, center, radius)
        pygame.draw.circle(surface, COLOR_AGENT_BORDER, center, radius, width=2)

    def render(self, agent_pos: Position) -> bool:
        """Actualiza la ventana con el estado actual y limita la velocidad a ``fps``."""
        if self._should_quit:
            return False

        if self._screen is None:
            self._init_display()

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self._should_quit = True
                return False

        assert self._screen is not None and self._clock is not None
        self.draw_frame(self._screen, agent_pos)
        pygame.display.flip()
        self._clock.tick(self._fps)
        return True

    def close(self) -> None:
        """Cierra limpiamente la ventana y los recursos de Pygame."""
        if self._screen is not None or pygame.display.get_init():
            pygame.display.quit()
        if pygame.get_init():
            pygame.quit()
        self._screen = None
        self._clock = None
