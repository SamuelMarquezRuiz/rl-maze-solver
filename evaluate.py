"""Script de evaluación de la Q-table entrenada y comparativa frente a BFS."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from agent import QLearningAgent
from maze import Maze, Position
from maze_env import Action, MazeEnv


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuración para la evaluación del agente entrenado."""

    episodes: int = 5
    maze_height: int = 11
    maze_width: int = 11
    max_steps: int = 200
    seed: int = 42
    q_table_path: Path = Path("q_table.npy")
    delay: float = 0.0
    render_mode: str = "human"
    fps: int = 15
    cell_size: int = 48


@dataclass(frozen=True)
class EpisodeResult:
    """Resumen de un episodio de evaluación ejecutado en modo explotación."""

    episode: int
    solved: bool
    steps: int
    total_reward: float
    trajectory: list[Position]


def bfs_shortest_path_length(maze: Maze) -> int | None:
    """Calcula la longitud mínima teórica (en pasos) desde inicio hasta salida con BFS."""
    queue: deque[tuple[Position, int]] = deque([(maze.start, 0)])
    visited: set[Position] = {maze.start}

    while queue:
        current, distance = queue.popleft()
        if current == maze.exit:
            return distance

        for neighbor in maze.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))

    return None


def _render_step_output(env: MazeEnv, *, delay: float) -> bool:
    """Renderiza el paso actual según ``env.render_mode``; devuelve ``False`` si se cierra."""
    if env.render_mode == "human":
        env.render()
        return not env.should_quit
    if env.render_mode == "ansi":
        rendered = env.render()
        if rendered is not None:
            print(rendered)
        if delay > 0:
            time.sleep(delay)
    return True


def run_evaluation_episode(
    env: MazeEnv,
    agent: QLearningAgent,
    episode_num: int,
    *,
    render_steps: bool = True,
    delay: float = 0.0,
) -> EpisodeResult:
    """Ejecuta un episodio con el agente y muestra su recorrido paso a paso."""
    _, info = env.reset()
    agent_state: Position = info.get("agent_pos", env.agent_pos)
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    trajectory: list[Position] = [env.agent_pos]

    if render_steps:
        print(f"\n{'=' * 60}")
        print(f"Episodio de prueba {episode_num} (epsilon={agent.epsilon:.2f})")
        print(f"Paso  0 | inicio | pos={env.agent_pos}")
        if not _render_step_output(env, delay=delay):
            return EpisodeResult(
                episode=episode_num,
                solved=False,
                steps=steps,
                total_reward=total_reward,
                trajectory=trajectory,
            )

    while not (terminated or truncated):
        if render_steps and env.should_quit:
            break

        action = agent.choose_action(agent_state)
        _, reward, terminated, truncated, info = env.step(action)
        agent_state = info.get("agent_pos", env.agent_pos)
        total_reward += reward
        steps += 1
        trajectory.append(env.agent_pos)

        if render_steps:
            print(
                f"Paso {steps:2d} | acción={Action(action).name:<5s} ({action}) | "
                f"pos={env.agent_pos} | reward={reward:+6.1f}"
            )
            if not _render_step_output(env, delay=delay):
                break

    if render_steps:
        if env.should_quit:
            status = "Interrumpido al cerrar ventana"
        elif terminated:
            status = "Salida alcanzada"
        else:
            status = "Truncado por límite de pasos"
        print(
            f"Resultado episodio {episode_num}: {status} en {steps} pasos "
            f"(recompensa total={total_reward:.2f})"
        )

    return EpisodeResult(
        episode=episode_num,
        solved=terminated,
        steps=steps,
        total_reward=total_reward,
        trajectory=trajectory,
    )


def evaluate_agent(
    env: MazeEnv,
    agent: QLearningAgent,
    episodes: int = 5,
    *,
    render_steps: bool = True,
    delay: float = 0.0,
) -> list[EpisodeResult]:
    """Evalúa al agente durante ``episodes`` episodios con ``epsilon = 0``."""
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 1:
        raise ValueError(f"episodes debe ser un entero >= 1; se recibió {episodes!r}.")

    agent.epsilon = 0.0
    results: list[EpisodeResult] = []
    for episode_num in range(1, episodes + 1):
        result = run_evaluation_episode(
            env,
            agent,
            episode_num,
            render_steps=render_steps,
            delay=delay,
        )
        results.append(result)
        if render_steps and env.should_quit:
            break
    return results


def print_comparison_summary(
    results: Sequence[EpisodeResult],
    bfs_optimal_steps: int | None,
) -> None:
    """Imprime la comparativa entre los episodios del agente y el óptimo de BFS."""
    if not results:
        raise ValueError("No hay resultados de evaluación para resumir.")

    print(f"\n{'=' * 60}")
    print("COMPARATIVA FINAL: AGENTE Q-LEARNING (epsilon=0) vs ÓPTIMO BFS")
    print(f"{'=' * 60}")

    bfs_label = str(bfs_optimal_steps) if bfs_optimal_steps is not None else "N/A"
    print(
        f"{'Episodio':>8} | {'Estado':<10} | {'Pasos Agente':>12} | "
        f"{'Óptimo BFS':>10} | {'Diferencia':>10} | {'Recompensa':>10}"
    )
    print("-" * 74)

    for res in results:
        status = "Resuelto" if res.solved else "Truncado"
        diff_str = (
            f"{res.steps - bfs_optimal_steps:+d}"
            if bfs_optimal_steps is not None
            else "N/A"
        )
        print(
            f"{res.episode:8d} | {status:<10} | {res.steps:12d} | "
            f"{bfs_label:>10} | {diff_str:>10} | {res.total_reward:10.2f}"
        )

    steps_arr = np.array([res.steps for res in results], dtype=np.float64)
    solved_count = sum(1 for res in results if res.solved)
    success_rate = 100.0 * solved_count / len(results)
    mean_steps = float(np.mean(steps_arr))
    min_steps = int(np.min(steps_arr))
    max_steps = int(np.max(steps_arr))

    print("-" * 74)
    print(f"Tasa de éxito           : {success_rate:.1f}% ({solved_count}/{len(results)})")
    print(
        f"Pasos del agente        : media={mean_steps:.2f}, "
        f"mín={min_steps}, máx={max_steps}"
    )

    if bfs_optimal_steps is not None:
        mean_diff = mean_steps - bfs_optimal_steps
        efficiency = (
            100.0 * bfs_optimal_steps / mean_steps if mean_steps > 0 else 0.0
        )
        print(f"Óptimo teórico (BFS)    : {bfs_optimal_steps} pasos")
        print(f"Diferencia media vs BFS : {mean_diff:+.2f} pasos")
        print(f"Eficiencia frente a BFS : {efficiency:.2f}%")
    else:
        print("Óptimo teórico (BFS)    : El laberinto no tiene solución.")


def parse_args() -> EvaluationConfig:
    """Procesa argumentos de línea de comandos opcionales."""
    defaults = EvaluationConfig()
    parser = argparse.ArgumentParser(
        description="Evalúa un agente Q-Learning entrenado y lo compara con BFS."
    )
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--height", type=int, default=defaults.maze_height)
    parser.add_argument("--width", type=int, default=defaults.maze_width)
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--q-table-path", type=Path, default=defaults.q_table_path)
    parser.add_argument("--delay", type=float, default=defaults.delay)
    parser.add_argument(
        "--render-mode",
        choices=["human", "ansi", "none"],
        default=defaults.render_mode,
    )
    parser.add_argument("--fps", type=int, default=defaults.fps)
    parser.add_argument("--cell-size", type=int, default=defaults.cell_size)

    args = parser.parse_args()
    return EvaluationConfig(
        episodes=args.episodes,
        maze_height=args.height,
        maze_width=args.width,
        max_steps=args.max_steps,
        seed=args.seed,
        q_table_path=args.q_table_path,
        delay=args.delay,
        render_mode=args.render_mode,
        fps=args.fps,
        cell_size=args.cell_size,
    )


def main() -> None:
    """Punto de entrada principal de evaluación y comparativa con BFS."""
    config = parse_args()

    maze = Maze.generate_random(
        height=config.maze_height,
        width=config.maze_width,
        seed=config.seed,
    )
    resolved_render_mode = (
        None if config.render_mode == "none" else config.render_mode
    )
    env = MazeEnv(
        maze=maze,
        max_steps=config.max_steps,
        render_mode=resolved_render_mode,
        render_fps=config.fps,
        cell_size=config.cell_size,
    )
    env.reset(seed=config.seed)

    agent = QLearningAgent(
        maze_shape=maze.shape,
        n_actions=env.action_space.n,
        epsilon=0.0,
        epsilon_min=0.0,
        seed=config.seed,
    )
    agent.load(config.q_table_path)

    bfs_optimal = bfs_shortest_path_length(maze)
    try:
        results = evaluate_agent(
            env,
            agent,
            episodes=config.episodes,
            render_steps=True,
            delay=config.delay,
        )
    finally:
        env.close()

    if results:
        print_comparison_summary(results, bfs_optimal)


if __name__ == "__main__":
    main()
