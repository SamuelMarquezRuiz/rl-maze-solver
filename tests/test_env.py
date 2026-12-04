"""Suite de pruebas automatizadas con pytest para Maze y MazeEnv."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
import warnings

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from maze import CellType, Maze, Position  # noqa: E402
from maze_env import (  # noqa: E402
    OBSERVATION_DIM,
    REWARD_COLLISION,
    REWARD_GOAL,
    REWARD_STEP,
    Action,
    MazeEnv,
)


def _bfs_shortest_distance(maze: Maze) -> int | None:
    """BFS independiente sobre ``maze.grid`` para verificar camino válido inicio->salida."""
    grid = maze.grid
    height, width = maze.shape
    queue: deque[tuple[Position, int]] = deque([(maze.start, 0)])
    visited: set[Position] = {maze.start}

    while queue:
        (row, col), dist = queue.popleft()
        if (row, col) == maze.exit:
            return dist

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < height and 0 <= nc < width:
                if int(grid[nr, nc]) != CellType.WALL and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))

    return None


@pytest.mark.parametrize(
    "height,width,seed",
    [
        (3, 5, 0),
        (5, 3, 1),
        (5, 5, 42),
        (7, 9, 123),
        (11, 11, 42),
        (15, 13, 99),
        (21, 21, 777),
    ],
)
def test_generated_maze_has_valid_bfs_path(
    height: int,
    width: int,
    seed: int,
) -> None:
    """Verifica con BFS que Maze.generate_random siempre produce laberintos resolubles."""
    maze = Maze.generate_random(height=height, width=width, seed=seed)

    distance = _bfs_shortest_distance(maze)
    assert distance is not None
    assert distance >= 1
    assert maze.is_solvable() is True

    assert np.all(maze.grid[0, :] == CellType.WALL)
    assert np.all(maze.grid[-1, :] == CellType.WALL)
    assert np.all(maze.grid[:, 0] == CellType.WALL)
    assert np.all(maze.grid[:, -1] == CellType.WALL)
    assert int(np.sum(maze.grid == CellType.START)) == 1
    assert int(np.sum(maze.grid == CellType.EXIT)) == 1


def test_generated_mazes_across_many_seeds_are_always_solvable() -> None:
    """Comprueba con BFS que 20 semillas consecutivas generan caminos válidos."""
    for seed in range(20):
        maze = Maze.generate_random(height=11, width=11, seed=seed)
        distance = _bfs_shortest_distance(maze)
        assert distance is not None and distance >= 1


def test_bfs_detects_unsolvable_predefined_maze() -> None:
    """Comprueba que BFS devuelve None si el camino entre inicio y salida está bloqueado."""
    blocked_maze = Maze(
        [
            [1, 1, 1, 1, 1],
            [1, 2, 1, 3, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    assert _bfs_shortest_distance(blocked_maze) is None
    assert blocked_maze.is_solvable() is False


@pytest.mark.parametrize(
    "action",
    [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT],
)
def test_wall_collision_returns_penalty_and_keeps_position(action: Action) -> None:
    """Chocar con una pared en cualquier dirección aplica -5.0 y no mueve al agente."""
    walled_maze = Maze(
        [
            [1, 1, 1, 1],
            [1, 2, 1, 3],
            [1, 1, 1, 1],
        ]
    )
    env = MazeEnv(walled_maze, max_steps=10)
    initial_obs, initial_info = env.reset(seed=42)
    initial_pos = env.agent_pos
    assert initial_pos == (1, 1)
    assert initial_info["agent_pos"] == (1, 1)

    obs, reward, terminated, truncated, info = env.step(action)

    assert reward == pytest.approx(REWARD_COLLISION)
    assert env.agent_pos == initial_pos
    assert info["agent_pos"] == initial_pos
    assert info["collided"] is True
    assert terminated is False
    assert truncated is False
    assert np.array_equal(obs, initial_obs)


@pytest.mark.parametrize("action", [Action.UP, Action.LEFT])
def test_out_of_bounds_collision_returns_penalty_and_keeps_position(
    action: Action,
) -> None:
    """Intentar salir de los límites aplica la penalización y mantiene la posición."""
    border_maze = Maze(
        [
            [2, 0, 3],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )
    env = MazeEnv(border_maze, max_steps=10)
    initial_obs, _ = env.reset(seed=7)

    obs, reward, terminated, truncated, info = env.step(action)

    assert reward == pytest.approx(REWARD_COLLISION)
    assert env.agent_pos == (0, 0)
    assert info["agent_pos"] == (0, 0)
    assert info["collided"] is True
    assert terminated is False
    assert truncated is False
    assert np.array_equal(obs, initial_obs)


def test_step_reward_goal_termination_and_truncation() -> None:
    """Verifica recompensa por paso (-0.1), llegada a salida (+100) y truncamiento."""
    corridor_maze = Maze(
        [
            [1, 1, 1, 1, 1],
            [1, 2, 0, 3, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    env = MazeEnv(corridor_maze, max_steps=5)
    env.reset()

    _, reward_step, term_step, trunc_step, info_step = env.step(Action.RIGHT)
    assert reward_step == pytest.approx(REWARD_STEP)
    assert env.agent_pos == (1, 2)
    assert term_step is False and trunc_step is False
    assert info_step["collided"] is False

    _, reward_goal, term_goal, trunc_goal, info_goal = env.step(Action.RIGHT)
    assert reward_goal == pytest.approx(REWARD_GOAL)
    assert env.agent_pos == (1, 3)
    assert term_goal is True and trunc_goal is False
    assert info_goal["reached_exit"] is True

    # Verificar truncamiento exacto al agotar max_steps sin alcanzar la salida.
    env_trunc = MazeEnv(corridor_maze, max_steps=2)
    env_trunc.reset()
    _, _, t1, tr1, _ = env_trunc.step(Action.RIGHT)
    assert t1 is False and tr1 is False
    _, _, t2, tr2, _ = env_trunc.step(Action.LEFT)
    assert t2 is False and tr2 is True


def test_maze_env_passes_check_env_without_warnings_or_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida MazeEnv con gymnasium.utils.env_checker.check_env sin errores ni warnings."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env_id = "MazeEnvCheckTest-v0"
    gym.envs.registry.pop(env_id, None)

    def _make_env(**kwargs: object) -> MazeEnv:
        maze = Maze.generate_random(height=7, width=7, seed=42)
        return MazeEnv(maze=maze, **kwargs)  # type: ignore[arg-type]

    gym.register(id=env_id, entry_point=_make_env)
    env: gym.Env | None = None
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            env = gym.make(env_id)
            check_env(env.unwrapped, skip_render_check=False, skip_close_check=False)

        assert caught_warnings == [], (
            f"Se emitieron advertencias inesperadas en check_env: "
            f"{[f'{w.category.__name__}: {w.message}' for w in caught_warnings]}"
        )
    finally:
        if env is not None:
            env.close()
        gym.envs.registry.pop(env_id, None)


def test_egocentric_observation_space_and_values() -> None:
    """Verifica el Box(11,) egocéntrico: vista 3x3 con relleno y dirección unitaria."""
    maze = Maze(
        [
            [2, 0, 0],
            [1, 0, 1],
            [0, 0, 3],
        ]
    )
    env = MazeEnv(maze)
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (OBSERVATION_DIM,) == (11,)
    assert env.observation_space.dtype == np.float32

    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert np.array_equal(
        obs[:9],
        np.array([1, 1, 1, 1, 2, 0, 1, 1, 0], dtype=np.float32),
    )
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert np.allclose(obs[9:], np.array([inv_sqrt2, inv_sqrt2], dtype=np.float32))
