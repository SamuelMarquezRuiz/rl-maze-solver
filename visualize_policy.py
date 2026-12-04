"""Script para visualizar el mapa de calor Q y la política óptima aprendida."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib
import numpy as np

from agent import load_q_table
from maze import CellType, Maze
from maze_env import Action

_ACTION_VECTORS: Final[dict[Action, tuple[float, float]]] = {
    Action.UP: (0.0, -1.0),
    Action.DOWN: (0.0, 1.0),
    Action.LEFT: (-1.0, 0.0),
    Action.RIGHT: (1.0, 0.0),
}


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuración para generar la gráfica de mapa de calor y política."""

    maze_height: int = 11
    maze_width: int = 11
    seed: int = 42
    q_table_path: Path = Path("q_table.npy")
    output_path: Path = Path("policy_heatmap.png")
    dpi: int = 300
    show: bool = False


def extract_policy_and_values(
    maze: Maze,
    q_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Valida la Q-table frente al laberinto y extrae ``max_a Q(s, a)`` y ``argmax_a Q(s, a)``."""
    expected_shape = (maze.height, maze.width, len(Action))
    if q_table.shape != expected_shape:
        raise ValueError(
            f"La forma de la Q-table {q_table.shape} no coincide con la "
            f"esperada {expected_shape}."
        )
    max_q = np.max(q_table, axis=2)
    best_actions = np.argmax(q_table, axis=2)
    return max_q, best_actions


def plot_policy_heatmap(
    maze: Maze,
    q_table: np.ndarray,
    output_path: str | Path = "policy_heatmap.png",
    *,
    dpi: int = 300,
    show: bool = False,
) -> Path:
    """Genera y guarda el mapa de calor de ``max(Q)`` con flechas de política óptima."""
    if not show:
        matplotlib.use("Agg")
    from matplotlib import patches
    import matplotlib.pyplot as plt

    max_q, best_actions = extract_policy_and_values(maze, q_table)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    walkable_non_exit = (maze.grid != CellType.WALL) & (maze.grid != CellType.EXIT)
    if not np.any(walkable_non_exit):
        raise ValueError("El laberinto no contiene celdas transitables no terminales.")

    vmin = float(np.min(max_q[walkable_non_exit]))
    vmax = float(np.max(max_q[walkable_non_exit]))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    masked_q = np.ma.masked_array(max_q, mask=~walkable_non_exit)
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad(color="#1f242d")

    fig_width = max(7.0, maze.width * 0.72)
    fig_height = max(6.2, maze.height * 0.65)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    image = ax.imshow(
        masked_q,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
    )

    # Resaltar la celda de salida (terminal, sin flecha de acción).
    exit_row, exit_col = maze.exit
    ax.add_patch(
        patches.Rectangle(
            (exit_col - 0.5, exit_row - 0.5),
            1.0,
            1.0,
            facecolor="#2ecc71",
            edgecolor="#ffffff",
            linewidth=1.8,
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
        fontsize=12,
        fontweight="bold",
        zorder=5,
    )

    # Resaltar el borde de la celda de inicio conservando su valor Q y flecha.
    start_row, start_col = maze.start
    ax.add_patch(
        patches.Rectangle(
            (start_col - 0.5, start_row - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="#ff5722",
            linewidth=2.2,
            zorder=3,
        )
    )
    start_norm = (float(max_q[start_row, start_col]) - vmin) / (vmax - vmin)
    start_label_color = "#111111" if start_norm > 0.65 else "#ffffff"
    ax.text(
        start_col - 0.40,
        start_row - 0.38,
        "S",
        ha="left",
        va="top",
        color=start_label_color,
        fontsize=8,
        fontweight="bold",
        zorder=5,
    )

    # Preparar flechas centradas para las celdas transitables con política definida.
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
            action = Action(int(best_actions[row, col]))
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

    # Cuadrícula alineada a los bordes de cada celda.
    ax.set_xticks(np.arange(maze.width))
    ax.set_yticks(np.arange(maze.height))
    ax.set_xticks(np.arange(-0.5, maze.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, maze.height, 1), minor=True)
    ax.grid(which="minor", color="#0f1117", linestyle="-", linewidth=0.9, alpha=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(
        "Mapa de calor de valores Q y política óptima aprendida",
        pad=14,
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Columna", fontsize=11)
    ax.set_ylabel("Fila", fontsize=11)

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\max_a Q(s, a)$", fontsize=11)

    legend_handles = [
        patches.Patch(
            facecolor="none", edgecolor="#ff5722", linewidth=2.0, label="Inicio (S)"
        ),
        patches.Patch(
            facecolor="#2ecc71", edgecolor="#ffffff", linewidth=1.2, label="Salida (E)"
        ),
        patches.Patch(facecolor="#1f242d", edgecolor="#0f1117", label="Pared"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=True,
        fontsize=9,
    )

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def parse_args() -> VisualizationConfig:
    """Procesa argumentos de línea de comandos opcionales."""
    defaults = VisualizationConfig()
    parser = argparse.ArgumentParser(
        description="Genera un mapa de calor de la Q-table y la política aprendida."
    )
    parser.add_argument("--height", type=int, default=defaults.maze_height)
    parser.add_argument("--width", type=int, default=defaults.maze_width)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--q-table-path", type=Path, default=defaults.q_table_path)
    parser.add_argument("--output-path", type=Path, default=defaults.output_path)
    parser.add_argument("--dpi", type=int, default=defaults.dpi)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()
    return VisualizationConfig(
        maze_height=args.height,
        maze_width=args.width,
        seed=args.seed,
        q_table_path=args.q_table_path,
        output_path=args.output_path,
        dpi=args.dpi,
        show=args.show,
    )


def main() -> None:
    """Punto de entrada principal para generar ``policy_heatmap.png``."""
    config = parse_args()
    maze = Maze.generate_random(
        height=config.maze_height,
        width=config.maze_width,
        seed=config.seed,
    )
    q_table = load_q_table(config.q_table_path)

    output_path = plot_policy_heatmap(
        maze,
        q_table,
        output_path=config.output_path,
        dpi=config.dpi,
        show=config.show,
    )

    walkable_non_exit = (maze.grid != CellType.WALL) & (maze.grid != CellType.EXIT)
    max_q = np.max(q_table, axis=2)[walkable_non_exit]
    print(
        f"Figura de política guardada en '{output_path}' ({config.dpi} DPI). "
        f"Rango max(Q): [{float(np.min(max_q)):.2f}, {float(np.max(max_q)):.2f}]."
    )


if __name__ == "__main__":
    main()
