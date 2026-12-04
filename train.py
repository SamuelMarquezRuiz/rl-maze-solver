"""Script de entrenamiento Q-Learning sobre MazeEnv con gráfica de convergencia."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from agent import QLearningAgent
from maze import Maze
from maze_env import MazeEnv


@dataclass(frozen=True)
class TrainingConfig:
    """Configuración de hiperparámetros y rutas de salida del entrenamiento."""

    episodes: int = 2000
    maze_height: int = 11
    maze_width: int = 11
    max_steps: int = 200
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.997
    moving_avg_window: int = 50
    seed: int = 42
    q_table_path: Path = Path("q_table.npy")
    plot_path: Path = Path("training_steps.png")
    show_plot: bool = False


@dataclass
class TrainingHistory:
    """Registro histórico de métricas obtenidas durante el entrenamiento."""

    episode_rewards: list[float]
    episode_steps: list[int]
    episode_successes: list[bool]


def compute_moving_average(
    values: Sequence[float | int],
    window: int = 50,
) -> np.ndarray:
    """Calcula la media móvil simple sobre una secuencia numérica."""
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"window debe ser un entero >= 1; se recibió {window!r}.")
    if len(values) < window:
        return np.array([], dtype=np.float64)

    arr = np.asarray(values, dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def train(
    env: MazeEnv,
    agent: QLearningAgent,
    episodes: int = 2000,
    *,
    log_interval: int = 200,
) -> TrainingHistory:
    """Entrena el agente Q-Learning durante ``episodes`` episodios en ``env``."""
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 1:
        raise ValueError(f"episodes debe ser un entero >= 1; se recibió {episodes!r}.")

    episode_rewards: list[float] = []
    episode_steps: list[int] = []
    episode_successes: list[bool] = []

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # Solo la llegada a la salida es estado terminal real para Bellman.
            agent.learn(state, action, reward, next_state, done=terminated)
            state = next_state
            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        episode_successes.append(terminated)
        agent.decay_epsilon()

        if log_interval > 0 and (episode % log_interval == 0 or episode == episodes):
            recent_start = max(0, len(episode_steps) - log_interval)
            avg_reward = float(np.mean(episode_rewards[recent_start:]))
            avg_steps = float(np.mean(episode_steps[recent_start:]))
            success_rate = 100.0 * float(np.mean(episode_successes[recent_start:]))
            print(
                f"Episodio {episode:4d}/{episodes} | "
                f"Recompensa media: {avg_reward:7.2f} | "
                f"Pasos medios: {avg_steps:6.2f} | "
                f"Éxito: {success_rate:5.1f}% | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    return TrainingHistory(
        episode_rewards=episode_rewards,
        episode_steps=episode_steps,
        episode_successes=episode_successes,
    )


def evaluate_greedy(
    env: MazeEnv,
    agent: QLearningAgent,
) -> tuple[bool, int, float]:
    """Evalúa la política aprendida sin exploración (``greedy=True``)."""
    state, _ = env.reset()
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = agent.choose_action(state, greedy=True)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps += 1

    return terminated, steps, total_reward


def plot_training_steps(
    episode_steps: Sequence[int],
    output_path: str | Path,
    *,
    window: int = 50,
    show: bool = False,
) -> Path:
    """Genera y guarda la gráfica de pasos por episodio y su media móvil."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(episode_steps) + 1)
    moving_avg = compute_moving_average(episode_steps, window=window)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        episodes,
        episode_steps,
        color="#4c72b0",
        alpha=0.35,
        linewidth=1.0,
        label="Pasos por episodio",
    )
    if moving_avg.size > 0:
        avg_episodes = np.arange(window, len(episode_steps) + 1)
        ax.plot(
            avg_episodes,
            moving_avg,
            color="#dd8452",
            linewidth=2.2,
            label=f"Media móvil ({window} episodios)",
        )

    ax.set_title("Convergencia de Q-Learning: Pasos por episodio")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Pasos por episodio")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def parse_args() -> TrainingConfig:
    """Procesa argumentos de línea de comandos opcionales."""
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        description="Entrena un agente Q-Learning en un laberinto 2D."
    )
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--height", type=int, default=defaults.maze_height)
    parser.add_argument("--width", type=int, default=defaults.maze_width)
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--epsilon", type=float, default=defaults.epsilon)
    parser.add_argument("--epsilon-min", type=float, default=defaults.epsilon_min)
    parser.add_argument("--epsilon-decay", type=float, default=defaults.epsilon_decay)
    parser.add_argument(
        "--window", type=int, default=defaults.moving_avg_window
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--q-table-path", type=Path, default=defaults.q_table_path)
    parser.add_argument("--plot-path", type=Path, default=defaults.plot_path)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()
    return TrainingConfig(
        episodes=args.episodes,
        maze_height=args.height,
        maze_width=args.width,
        max_steps=args.max_steps,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        moving_avg_window=args.window,
        seed=args.seed,
        q_table_path=args.q_table_path,
        plot_path=args.plot_path,
        show_plot=args.show,
    )


def main() -> None:
    """Punto de entrada principal del entrenamiento y generación de artefactos."""
    config = parse_args()

    maze = Maze.generate_random(
        height=config.maze_height,
        width=config.maze_width,
        seed=config.seed,
    )
    env = MazeEnv(maze=maze, max_steps=config.max_steps)
    env.reset(seed=config.seed)

    agent = QLearningAgent(
        maze_shape=maze.shape,
        n_actions=env.action_space.n,
        alpha=config.alpha,
        gamma=config.gamma,
        epsilon=config.epsilon,
        epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay,
        seed=config.seed,
    )

    print(
        f"Iniciando entrenamiento ({config.episodes} episodios) en laberinto "
        f"{maze.shape[0]}x{maze.shape[1]} (inicio={maze.start}, salida={maze.exit})..."
    )
    history = train(env, agent, episodes=config.episodes)

    saved_q_path = agent.save(config.q_table_path)
    saved_plot_path = plot_training_steps(
        history.episode_steps,
        config.plot_path,
        window=config.moving_avg_window,
        show=config.show_plot,
    )

    solved, eval_steps, eval_reward = evaluate_greedy(env, agent)
    print(
        f"\nEntrenamiento finalizado. Q-table guardada en '{saved_q_path}' "
        f"y gráfica en '{saved_plot_path}'."
    )
    print(
        f"Evaluación greedy: resuelto={solved}, pasos={eval_steps}, "
        f"recompensa={eval_reward:.2f}"
    )


if __name__ == "__main__":
    main()
