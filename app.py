"""Panel de control interactivo con Streamlit para entrenar y visualizar el agente."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time

import matplotlib

matplotlib.use("Agg")
from matplotlib import patches
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

from agent import QLearningAgent
from evaluate import bfs_shortest_path_length
from maze import CellType, Maze, Position
from maze_env import MazeEnv
from renderer import (
    COLOR_AGENT,
    COLOR_AGENT_BORDER,
    COLOR_EXIT,
    COLOR_GRID_LINE,
    COLOR_PATH,
    COLOR_START,
    COLOR_WALL,
)
from train import TrainingHistory, compute_moving_average
from visualize_policy import _ACTION_VECTORS, extract_policy_and_values

_ODD_MAZE_SIZES: tuple[int, ...] = (5, 7, 9, 11, 13, 15, 17, 19, 21)
_CELL_RGB: dict[CellType, tuple[int, int, int]] = {
    CellType.WALL: COLOR_WALL,
    CellType.PATH: COLOR_PATH,
    CellType.START: COLOR_START,
    CellType.EXIT: COLOR_EXIT,
}
_COLOR_TRAIL: tuple[int, int, int] = (253, 230, 138)


@dataclass(frozen=True)
class DashboardResult:
    """Estado completo del último entrenamiento y su evaluación greedy."""

    maze: Maze
    q_table: np.ndarray
    history: TrainingHistory
    solved: bool
    eval_steps: int
    eval_reward: float
    trajectory: list[Position]
    bfs_optimal_steps: int | None
    episodes: int


def run_training_with_progress(
    env: MazeEnv,
    agent: QLearningAgent,
    episodes: int,
    *,
    progress_callback: Callable[[int, int, float, int], None] | None = None,
) -> TrainingHistory:
    """Entrena el agente durante ``episodes`` episodios notificando el progreso."""
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 1:
        raise ValueError(f"episodes debe ser un entero >= 1; se recibió {episodes!r}.")

    episode_rewards: list[float] = []
    episode_steps: list[int] = []
    episode_successes: list[bool] = []
    update_step = max(1, episodes // 100)

    for episode in range(1, episodes + 1):
        _, info = env.reset()
        agent_state: Position = info.get("agent_pos", env.agent_pos)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = agent.choose_action(agent_state)
            _, reward, terminated, truncated, info = env.step(action)
            next_agent_state: Position = info.get("agent_pos", env.agent_pos)
            agent.learn(
                agent_state,
                action,
                reward,
                next_agent_state,
                done=terminated,
            )
            agent_state = next_agent_state
            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        episode_successes.append(terminated)
        agent.decay_epsilon()

        if progress_callback is not None and (
            episode % update_step == 0 or episode == episodes
        ):
            progress_callback(episode, episodes, total_reward, steps)

    return TrainingHistory(
        episode_rewards=episode_rewards,
        episode_steps=episode_steps,
        episode_successes=episode_successes,
    )


def evaluate_greedy_trajectory(
    env: MazeEnv,
    agent: QLearningAgent,
) -> tuple[bool, int, float, list[Position]]:
    """Ejecuta un episodio en modo explotación pura y devuelve su trayectoria."""
    _, info = env.reset()
    agent_state: Position = info.get("agent_pos", env.agent_pos)
    trajectory: list[Position] = [agent_state]
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = agent.choose_action(agent_state, greedy=True)
        _, reward, terminated, truncated, info = env.step(action)
        agent_state = info.get("agent_pos", env.agent_pos)
        trajectory.append(agent_state)
        total_reward += reward
        steps += 1

    return terminated, steps, total_reward, trajectory


def build_convergence_figure(
    episode_steps: Sequence[int],
    *,
    window: int = 50,
) -> Figure:
    """Construye la figura Matplotlib con los pasos por episodio y su media móvil."""
    episodes = np.arange(1, len(episode_steps) + 1)
    moving_avg = compute_moving_average(episode_steps, window=window)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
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

    ax.set_title("Convergencia del aprendizaje", fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Pasos por episodio")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig


def build_policy_heatmap_figure(
    maze: Maze,
    q_table: np.ndarray,
) -> Figure:
    """Construye el mapa de calor de ``max(Q)`` con flechas de la política aprendida."""
    max_q, best_actions = extract_policy_and_values(maze, q_table)
    walkable_non_exit = (maze.grid != CellType.WALL) & (maze.grid != CellType.EXIT)

    vmin = float(np.min(max_q[walkable_non_exit]))
    vmax = float(np.max(max_q[walkable_non_exit]))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    masked_q = np.ma.masked_array(max_q, mask=~walkable_non_exit)
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad(color="#1f242d")

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    image = ax.imshow(
        masked_q,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
    )

    exit_row, exit_col = maze.exit
    ax.add_patch(
        patches.Rectangle(
            (exit_col - 0.5, exit_row - 0.5),
            1.0,
            1.0,
            facecolor="#2ecc71",
            edgecolor="#ffffff",
            linewidth=1.6,
            zorder=3,
        )
    )
    ax.text(
        exit_col,
        exit_row,
        "E",
        ha="center",
        va="center",
        color="#0b2e13",
        fontsize=11,
        fontweight="bold",
        zorder=5,
    )

    start_row, start_col = maze.start
    ax.add_patch(
        patches.Rectangle(
            (start_col - 0.5, start_row - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="#ff5722",
            linewidth=2.0,
            zorder=3,
        )
    )

    xs: list[int] = []
    ys: list[int] = []
    us: list[float] = []
    vs: list[float] = []
    arrow_colors: list[str] = []

    for row in range(maze.height):
        for col in range(maze.width):
            if not walkable_non_exit[row, col]:
                continue
            cell_q = q_table[row, col]
            if np.allclose(cell_q, cell_q[0]):
                continue
            action = next(
                act for act in _ACTION_VECTORS if int(act) == int(best_actions[row, col])
            )
            u, v = _ACTION_VECTORS[action]
            norm_val = (float(max_q[row, col]) - vmin) / (vmax - vmin)
            xs.append(col)
            ys.append(row)
            us.append(u)
            vs.append(v)
            arrow_colors.append("#111111" if norm_val > 0.65 else "#ffffff")

    if xs:
        ax.quiver(
            xs,
            ys,
            us,
            vs,
            color=arrow_colors,
            angles="xy",
            scale_units="xy",
            scale=1.75,
            pivot="middle",
            width=0.0085,
            headwidth=3.8,
            headlength=4.2,
            headaxislength=3.6,
            zorder=4,
        )

    ax.set_xticks(np.arange(maze.width))
    ax.set_yticks(np.arange(maze.height))
    ax.set_xticks(np.arange(-0.5, maze.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, maze.height, 1), minor=True)
    ax.grid(which="minor", color="#0f1117", linestyle="-", linewidth=0.8, alpha=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title("Mapa de calor de valores Q y política óptima", fontweight="bold")
    ax.set_xlabel("Columna")
    ax.set_ylabel("Fila")

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\max_a Q(s, a)$")
    fig.tight_layout()
    return fig


def render_trajectory_frame(
    maze: Maze,
    trajectory: Sequence[Position],
    step_idx: int,
    *,
    cell_size: int = 40,
) -> Image.Image:
    """Renderiza una imagen PIL del laberinto con la estela y posición del agente."""
    if not trajectory:
        raise ValueError("La trayectoria no puede estar vacía.")
    if not (0 <= step_idx < len(trajectory)):
        raise ValueError(
            f"step_idx fuera de rango: {step_idx} para trayectoria de longitud {len(trajectory)}."
        )

    width_px = maze.width * cell_size
    height_px = maze.height * cell_size
    image = Image.new("RGB", (width_px, height_px), COLOR_PATH)
    draw = ImageDraw.Draw(image)
    visited = set(trajectory[: step_idx + 1])

    for row in range(maze.height):
        y0 = row * cell_size
        y1 = y0 + cell_size - 1
        for col in range(maze.width):
            x0 = col * cell_size
            x1 = x0 + cell_size - 1
            cell_type = CellType(int(maze.grid[row, col]))
            fill_color = _CELL_RGB[cell_type]
            if cell_type == CellType.PATH and (row, col) in visited:
                fill_color = _COLOR_TRAIL
            draw.rectangle([x0, y0, x1, y1], fill=fill_color, outline=COLOR_GRID_LINE)

    agent_row, agent_col = trajectory[step_idx]
    cx = agent_col * cell_size + cell_size // 2
    cy = agent_row * cell_size + cell_size // 2
    radius = max(4, int(cell_size * 0.34))
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        fill=COLOR_AGENT,
        outline=COLOR_AGENT_BORDER,
        width=2,
    )
    return image


def main() -> None:
    """Renderiza la interfaz principal de control en Streamlit."""
    st.set_page_config(
        page_title="RL Maze Solver",
        page_icon="🧭",
        layout="wide",
    )

    st.title("Panel de Control — RL Maze Solver (Q-Learning)")
    st.caption(
        "Configura las dimensiones del laberinto y los hiperparámetros de Q-Learning "
        "en la barra lateral para entrenar y visualizar el comportamiento del agente."
    )

    with st.sidebar:
        st.header("Configuración")
        height = st.selectbox(
            "Alto del laberinto",
            options=_ODD_MAZE_SIZES,
            index=_ODD_MAZE_SIZES.index(11),
        )
        width = st.selectbox(
            "Ancho del laberinto",
            options=_ODD_MAZE_SIZES,
            index=_ODD_MAZE_SIZES.index(11),
        )
        seed = int(
            st.number_input(
                "Semilla aleatoria",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
            )
        )
        st.divider()
        alpha = st.slider(
            "Tasa de aprendizaje (alpha)",
            min_value=0.01,
            max_value=1.00,
            value=0.10,
            step=0.01,
        )
        gamma = st.slider(
            "Factor de descuento (gamma)",
            min_value=0.50,
            max_value=0.99,
            value=0.95,
            step=0.01,
        )
        epsilon_decay = st.slider(
            "Decaimiento de epsilon (epsilon_decay)",
            min_value=0.900,
            max_value=0.999,
            value=0.997,
            step=0.001,
            format="%.3f",
        )
        episodes = st.slider(
            "Número de episodios",
            min_value=100,
            max_value=5000,
            value=2000,
            step=100,
        )
        train_clicked = st.button(
            "Entrenar Agente",
            type="primary",
            width="stretch",
        )

    if train_clicked:
        maze = Maze.generate_random(height=height, width=width, seed=seed)
        max_steps = max(200, height * width * 2)
        env = MazeEnv(maze=maze, max_steps=max_steps)
        env.reset(seed=seed)

        agent = QLearningAgent(
            maze_shape=maze.shape,
            n_actions=env.action_space.n,
            alpha=alpha,
            gamma=gamma,
            epsilon=1.0,
            epsilon_min=0.01,
            epsilon_decay=epsilon_decay,
            seed=seed,
        )

        progress_bar = st.progress(0.0, text="Iniciando entrenamiento...")

        def _update_progress(
            current_ep: int,
            total_eps: int,
            last_reward: float,
            last_steps: int,
        ) -> None:
            progress_bar.progress(
                current_ep / total_eps,
                text=(
                    f"Entrenando: episodio {current_ep}/{total_eps} | "
                    f"pasos={last_steps} | recompensa={last_reward:.1f}"
                ),
            )

        history = run_training_with_progress(
            env,
            agent,
            episodes,
            progress_callback=_update_progress,
        )
        progress_bar.progress(
            1.0,
            text=f"Entrenamiento completado ({episodes} episodios).",
        )

        solved, eval_steps, eval_reward, trajectory = evaluate_greedy_trajectory(
            env, agent
        )
        bfs_optimal = bfs_shortest_path_length(maze)

        st.session_state["training_result"] = DashboardResult(
            maze=maze,
            q_table=agent.q_table.copy(),
            history=history,
            solved=solved,
            eval_steps=eval_steps,
            eval_reward=eval_reward,
            trajectory=trajectory,
            bfs_optimal_steps=bfs_optimal,
            episodes=episodes,
        )
        st.session_state["anim_step"] = 0

    result: DashboardResult | None = st.session_state.get("training_result")
    if result is None:
        st.info(
            "Ajusta los parámetros en la barra lateral y pulsa **Entrenar Agente** "
            "para iniciar el entrenamiento."
        )
        return

    recent_window = min(50, len(result.history.episode_successes))
    recent_success = 100.0 * float(
        np.mean(result.history.episode_successes[-recent_window:])
    )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric(
        "Estado evaluación (ε=0)",
        "Resuelto" if result.solved else "Truncado",
    )
    delta_bfs = (
        f"{result.eval_steps - result.bfs_optimal_steps:+d} vs BFS"
        if result.bfs_optimal_steps is not None
        else None
    )
    col_m2.metric("Pasos del agente", f"{result.eval_steps}", delta=delta_bfs)
    col_m3.metric(
        "Óptimo teórico (BFS)",
        f"{result.bfs_optimal_steps} pasos"
        if result.bfs_optimal_steps is not None
        else "N/A",
    )
    col_m4.metric(f"Éxito (últimos {recent_window} ep.)", f"{recent_success:.1f}%")

    col_conv, col_heat = st.columns(2)
    with col_conv:
        st.subheader("Evolución de pasos por episodio")
        fig_conv = build_convergence_figure(result.history.episode_steps, window=50)
        st.pyplot(fig_conv, width="stretch")
        plt.close(fig_conv)

    with col_heat:
        st.subheader("Mapa de calor de la política")
        fig_heat = build_policy_heatmap_figure(result.maze, result.q_table)
        st.pyplot(fig_heat, width="stretch")
        plt.close(fig_heat)

    st.subheader("Secuencia y animación del recorrido óptimo")
    total_traj_steps = len(result.trajectory) - 1
    cell_size = max(24, min(48, 520 // max(result.maze.height, result.maze.width)))

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    with ctrl_col1:
        selected_step = st.slider(
            "Inspeccionar paso del recorrido",
            min_value=0,
            max_value=max(0, total_traj_steps),
            key="anim_step",
        )
    with ctrl_col2:
        anim_fps = st.slider(
            "Velocidad (FPS)",
            min_value=2,
            max_value=30,
            value=12,
        )
    with ctrl_col3:
        st.write("")
        play_clicked = st.button("Reproducir animación", width="stretch")

    frame_slot = st.empty()
    if play_clicked:
        frame_delay = 1.0 / float(anim_fps)
        for idx in range(len(result.trajectory)):
            frame = render_trajectory_frame(
                result.maze,
                result.trajectory,
                idx,
                cell_size=cell_size,
            )
            frame_slot.image(
                frame,
                caption=f"Paso {idx}/{total_traj_steps} — Posición {result.trajectory[idx]}",
                width="content",
            )
            time.sleep(frame_delay)
    else:
        frame = render_trajectory_frame(
            result.maze,
            result.trajectory,
            selected_step,
            cell_size=cell_size,
        )
        frame_slot.image(
            frame,
            caption=f"Paso {selected_step}/{total_traj_steps} — Posición {result.trajectory[selected_step]}",
            width="content",
        )


if __name__ == "__main__":
    main()
