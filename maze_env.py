"""Entorno compatible con Gymnasium para resolver laberintos 2D."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Final

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from maze import Maze, Position


class Action(IntEnum):
    """Acciones discretas disponibles para el agente."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


_ACTION_DELTAS: Final[dict[Action, Position]] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}

REWARD_GOAL: Final[float] = 100.0
REWARD_COLLISION: Final[float] = -5.0
REWARD_STEP: Final[float] = -0.1


class MazeEnv(gym.Env[np.ndarray, int]):
    """Entorno Gymnasium basado en la clase ``Maze``.

    Espacio de acciones:
        - ``0``: Arriba
        - ``1``: Abajo
        - ``2``: Izquierda
        - ``3``: Derecha

    Espacio de observación:
        Vector NumPy ``[fila, columna]`` (``MultiDiscrete([height, width])``)
        con las coordenadas actuales del agente.

    Sistema de recompensas:
        - ``+100.0`` al alcanzar la salida (``terminated=True``).
        - ``-5.0`` al chocar con una pared o salir de los límites (mantiene la posición).
        - ``-0.1`` por cada paso válido que no alcanza la salida.
    """

    metadata: dict[str, Any] = {
        "render_modes": ["human", "ansi"],
        "render_fps": 4,
    }

    def __init__(
        self,
        maze: Maze,
        max_steps: int | None = None,
        render_mode: str | None = None,
    ) -> None:
        """Inicializa el entorno Gymnasium sobre una instancia de ``Maze``."""
        if not isinstance(maze, Maze):
            raise TypeError(
                f"maze debe ser una instancia de Maze; se recibió {type(maze).__name__}."
            )
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode inválido: {render_mode!r}. "
                f"Opciones válidas: {self.metadata['render_modes']}."
            )

        if max_steps is None:
            resolved_max_steps = maze.height * maze.width * 2
        else:
            if (
                not isinstance(max_steps, int)
                or isinstance(max_steps, bool)
                or max_steps < 1
            ):
                raise ValueError(
                    f"max_steps debe ser un entero >= 1; se recibió {max_steps!r}."
                )
            resolved_max_steps = max_steps

        super().__init__()
        self._maze: Maze = maze
        self._max_steps: int = resolved_max_steps
        self.render_mode: str | None = render_mode

        self.action_space: spaces.Discrete = spaces.Discrete(len(Action))
        self.observation_space: spaces.MultiDiscrete = spaces.MultiDiscrete(
            [maze.height, maze.width]
        )

        self._agent_pos: Position = maze.start
        self._steps: int = 0

    @property
    def maze(self) -> Maze:
        """Instancia de ``Maze`` asociada al entorno."""
        return self._maze

    @property
    def agent_pos(self) -> Position:
        """Posición actual ``(fila, columna)`` del agente."""
        return self._agent_pos

    @property
    def steps(self) -> int:
        """Número de pasos ejecutados en el episodio actual."""
        return self._steps

    @property
    def max_steps(self) -> int:
        """Límite máximo de pasos por episodio antes de truncar."""
        return self._max_steps

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reinicia el episodio colocando al agente en la posición de inicio."""
        super().reset(seed=seed)
        self._agent_pos = self._maze.start
        self._steps = 0
        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int | np.integer,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Ejecuta una acción del agente y devuelve ``(obs, reward, terminated, truncated, info)``."""
        if (
            not isinstance(action, (int, np.integer))
            or isinstance(action, bool)
            or not self.action_space.contains(int(action))
        ):
            raise ValueError(
                f"Acción inválida: {action!r}. Debe ser un entero entre 0 y 3."
            )

        self._steps += 1
        dr, dc = _ACTION_DELTAS[Action(int(action))]
        row, col = self._agent_pos
        next_pos: Position = (row + dr, col + dc)

        if not self._maze.is_walkable(next_pos):
            reward = REWARD_COLLISION
            terminated = False
            collided = True
        else:
            self._agent_pos = next_pos
            collided = False
            if self._agent_pos == self._maze.exit:
                reward = REWARD_GOAL
                terminated = True
            else:
                reward = REWARD_STEP
                terminated = False

        truncated = (not terminated) and (self._steps >= self._max_steps)
        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            self._get_info(collided=collided),
        )

    def _get_obs(self) -> np.ndarray:
        """Construye el vector de observación ``[fila, columna]``."""
        return np.array(self._agent_pos, dtype=np.int64)

    def _get_info(self, *, collided: bool = False) -> dict[str, Any]:
        """Construye el diccionario auxiliar de información del estado."""
        exit_row, exit_col = self._maze.exit
        agent_row, agent_col = self._agent_pos
        distance_to_exit = abs(agent_row - exit_row) + abs(agent_col - exit_col)
        return {
            "steps": self._steps,
            "max_steps": self._max_steps,
            "distance_to_exit": int(distance_to_exit),
            "collided": collided,
            "reached_exit": self._agent_pos == self._maze.exit,
        }

    def render(self) -> str | None:
        """Renderiza el estado actual del entorno según ``render_mode``."""
        if self.render_mode == "ansi":
            return self._maze.to_ascii(agent_pos=self._agent_pos)
        if self.render_mode == "human":
            self._maze.render(agent_pos=self._agent_pos)
            return None
        return None

    def close(self) -> None:
        """Libera recursos asociados al entorno."""
        pass


if __name__ == "__main__":
    demo_maze = Maze.generate_random(height=9, width=11, seed=42)
    env = MazeEnv(maze=demo_maze, max_steps=50, render_mode="human")
    obs, info = env.reset(seed=42)
    print(f"Observación inicial: {obs.tolist()}, info={info}")
    env.render()

    for step_idx in range(5):
        action = int(env.action_space.sample())
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"\nPaso {step_idx + 1} | acción={Action(action).name} ({action}) | "
            f"obs={obs.tolist()} | reward={reward} | "
            f"terminated={terminated} | truncated={truncated}"
        )
        env.render()
        if terminated or truncated:
            break
