"""Módulo de agente Q-Learning tabular implementado en Python puro y NumPy."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import TypeAlias

import numpy as np

State: TypeAlias = tuple[int, int] | Sequence[int] | np.ndarray


def _validate_q_table_array(q_table: np.ndarray) -> None:
    """Valida que el arreglo sea una Q-table 3D numérica no booleana y no vacía."""
    if not isinstance(q_table, np.ndarray):
        raise TypeError(
            f"q_table debe ser un np.ndarray; se recibió {type(q_table).__name__}."
        )
    if q_table.ndim != 3:
        raise ValueError(
            f"La Q-table debe tener 3 dimensiones (filas, columnas, acciones); "
            f"se recibió ndim={q_table.ndim}."
        )
    if any(dim < 1 for dim in q_table.shape):
        raise ValueError(
            f"Todas las dimensiones de la Q-table deben ser >= 1; shape={q_table.shape}."
        )
    if not np.issubdtype(q_table.dtype, np.number) or np.issubdtype(
        q_table.dtype, np.bool_
    ):
        raise ValueError(
            f"La Q-table debe tener dtype numérico; se recibió dtype={q_table.dtype}."
        )


def save_q_table(q_table: np.ndarray, file_path: str | Path) -> Path:
    """Guarda una Q-table en disco en formato binario ``.npy``.

    Si ``file_path`` no termina en ``.npy``, añade la extensión automáticamente.
    Crea los directorios padre si no existen y devuelve la ruta final escrita.
    """
    _validate_q_table_array(q_table)
    path = Path(file_path)
    if path.suffix.lower() != ".npy":
        path = Path(f"{path}.npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, q_table)
    return path


def load_q_table(file_path: str | Path) -> np.ndarray:
    """Carga una Q-table desde un archivo ``.npy`` y devuelve un arreglo ``float64``."""
    path = Path(file_path)
    if not path.exists() and path.suffix.lower() != ".npy":
        candidate = Path(f"{path}.npy")
        if candidate.exists():
            path = candidate

    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de Q-table: {path}")

    loaded = np.load(path, allow_pickle=False)
    _validate_q_table_array(loaded)
    return loaded.astype(np.float64, copy=True)


class QLearningAgent:
    """Agente tabular de Q-Learning con política epsilon-greedy."""

    def __init__(
        self,
        maze_shape: tuple[int, int],
        n_actions: int | np.integer = 4,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        """Inicializa la Q-table con ceros y valida los hiperparámetros."""
        validated_shape = self._validate_maze_shape(maze_shape)
        if (
            not isinstance(n_actions, (int, np.integer))
            or isinstance(n_actions, bool)
            or int(n_actions) < 1
        ):
            raise ValueError(
                f"n_actions debe ser un entero >= 1; se recibió {n_actions!r}."
            )
        resolved_n_actions = int(n_actions)

        self._alpha: float = self._validate_unit_float(
            "alpha", alpha, allow_zero=False
        )
        self._gamma: float = self._validate_unit_float(
            "gamma", gamma, allow_zero=True
        )
        self._epsilon: float = self._validate_unit_float(
            "epsilon", epsilon, allow_zero=True
        )
        self._epsilon_min: float = self._validate_unit_float(
            "epsilon_min", epsilon_min, allow_zero=True
        )
        self._epsilon_decay: float = self._validate_unit_float(
            "epsilon_decay", epsilon_decay, allow_zero=False
        )

        self._maze_shape: tuple[int, int] = validated_shape
        self._n_actions: int = resolved_n_actions
        self._q_table: np.ndarray = np.zeros(
            (validated_shape[0], validated_shape[1], resolved_n_actions),
            dtype=np.float64,
        )
        self._rng: np.random.Generator = np.random.default_rng(seed)

    @staticmethod
    def _validate_maze_shape(maze_shape: tuple[int, int]) -> tuple[int, int]:
        """Valida que ``maze_shape`` sea un par de enteros ``(height, width)`` >= 1."""
        if not isinstance(maze_shape, Sequence) or isinstance(
            maze_shape, (str, bytes)
        ) or len(maze_shape) != 2:
            raise ValueError(
                f"maze_shape debe ser una tupla (height, width); se recibió {maze_shape!r}."
            )
        height, width = maze_shape[0], maze_shape[1]
        if (
            not isinstance(height, (int, np.integer))
            or isinstance(height, bool)
            or not isinstance(width, (int, np.integer))
            or isinstance(width, bool)
            or int(height) < 1
            or int(width) < 1
        ):
            raise ValueError(
                f"Las dimensiones de maze_shape deben ser enteros >= 1; "
                f"se recibió {maze_shape!r}."
            )
        return (int(height), int(width))

    @staticmethod
    def _validate_unit_float(
        name: str,
        value: float,
        *,
        allow_zero: bool,
    ) -> float:
        """Valida hiperparámetros flotantes en ``[0, 1]`` o ``(0, 1]``."""
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.number)
        ):
            raise ValueError(f"{name} debe ser un número real; se recibió {value!r}.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} debe ser finito; se recibió {value!r}.")
        lower_ok = numeric >= 0.0 if allow_zero else numeric > 0.0
        if not (lower_ok and numeric <= 1.0):
            bound = "[0.0, 1.0]" if allow_zero else "(0.0, 1.0]"
            raise ValueError(f"{name} debe estar en {bound}; se recibió {value!r}.")
        return numeric

    @property
    def q_table(self) -> np.ndarray:
        """Matriz 3D de valores Q con forma ``(height, width, n_actions)``."""
        return self._q_table

    @property
    def maze_shape(self) -> tuple[int, int]:
        """Dimensiones ``(height, width)`` del laberinto asociado."""
        return self._maze_shape

    @property
    def n_actions(self) -> int:
        """Número de acciones discretas disponibles."""
        return self._n_actions

    @property
    def alpha(self) -> float:
        """Tasa de aprendizaje (alpha)."""
        return self._alpha

    @property
    def gamma(self) -> float:
        """Factor de descuento (gamma)."""
        return self._gamma

    @property
    def epsilon(self) -> float:
        """Probabilidad actual de exploración epsilon-greedy."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value: float) -> None:
        self._epsilon = self._validate_unit_float("epsilon", value, allow_zero=True)

    @property
    def epsilon_min(self) -> float:
        """Valor mínimo permitido para ``epsilon`` tras el decaimiento."""
        return self._epsilon_min

    @property
    def epsilon_decay(self) -> float:
        """Factor multiplicativo aplicado a ``epsilon`` tras cada episodio."""
        return self._epsilon_decay

    def _normalize_state(self, state: State) -> tuple[int, int]:
        """Valida y convierte un estado ``(fila, columna)`` en tupla de enteros."""
        if isinstance(state, np.ndarray):
            if (
                state.ndim != 1
                or state.shape[0] != 2
                or not np.issubdtype(state.dtype, np.integer)
                or np.issubdtype(state.dtype, np.bool_)
            ):
                raise ValueError(
                    f"Estado inválido: {state!r}. Se esperaba un vector entero 1D de longitud 2."
                )
            row, col = int(state[0]), int(state[1])
        elif (
            isinstance(state, Sequence)
            and not isinstance(state, (str, bytes))
            and len(state) == 2
        ):
            raw_row, raw_col = state[0], state[1]
            if (
                not isinstance(raw_row, (int, np.integer))
                or isinstance(raw_row, bool)
                or not isinstance(raw_col, (int, np.integer))
                or isinstance(raw_col, bool)
            ):
                raise ValueError(
                    f"Las coordenadas del estado deben ser enteras; se recibió {state!r}."
                )
            row, col = int(raw_row), int(raw_col)
        else:
            raise ValueError(
                f"Estado inválido: {state!r}. Se esperaba (fila, columna)."
            )

        height, width = self._maze_shape
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError(
                f"Estado {(row, col)} fuera de los límites del laberinto {self._maze_shape}."
            )
        return (row, col)

    def _validate_action(self, action: int | np.integer) -> int:
        """Valida que la acción sea un entero en ``[0, n_actions)``."""
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError(
                f"Acción inválida: {action!r}. Debe ser un entero en [0, {self._n_actions})."
            )
        idx = int(action)
        if not (0 <= idx < self._n_actions):
            raise ValueError(
                f"Acción fuera de rango: {idx}. Debe estar en [0, {self._n_actions})."
            )
        return idx

    def choose_action(self, state: State, *, greedy: bool = False) -> int:
        """Selecciona una acción usando política epsilon-greedy.

        Con ``greedy=True`` ignora ``epsilon`` y explota siempre la mejor acción
        conocida, rompiendo empates de forma aleatoria.
        """
        row, col = self._normalize_state(state)

        if not greedy and float(self._rng.random()) < self._epsilon:
            return int(self._rng.integers(0, self._n_actions))

        q_values = self._q_table[row, col]
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_q)
        return int(self._rng.choice(best_actions))

    def learn(
        self,
        state: State,
        action: int | np.integer,
        reward: float,
        next_state: State,
        done: bool,
    ) -> float:
        """Actualiza la Q-table aplicando la ecuación de Bellman y devuelve el error TD."""
        row, col = self._normalize_state(state)
        next_row, next_col = self._normalize_state(next_state)
        action_idx = self._validate_action(action)

        current_q = float(self._q_table[row, col, action_idx])
        if done:
            target = float(reward)
        else:
            best_next_q = float(np.max(self._q_table[next_row, next_col]))
            target = float(reward) + self._gamma * best_next_q

        td_error = target - current_q
        self._q_table[row, col, action_idx] = current_q + self._alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> float:
        """Reduce ``epsilon`` multiplicativamente tras un episodio hasta ``epsilon_min``."""
        self._epsilon = max(self._epsilon_min, self._epsilon * self._epsilon_decay)
        return self._epsilon

    def save(self, file_path: str | Path) -> Path:
        """Guarda la Q-table del agente en formato ``.npy``."""
        return save_q_table(self._q_table, file_path)

    def load(self, file_path: str | Path) -> None:
        """Carga una Q-table desde ``.npy`` verificando que su forma coincida."""
        loaded = load_q_table(file_path)
        if loaded.shape != self._q_table.shape:
            raise ValueError(
                f"La Q-table cargada tiene forma {loaded.shape}, incompatible "
                f"con la esperada {self._q_table.shape}."
            )
        self._q_table = loaded


if __name__ == "__main__":
    import tempfile

    agent = QLearningAgent(
        maze_shape=(5, 5),
        n_actions=4,
        alpha=0.2,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9,
        seed=42,
    )
    print(f"Q-table inicial: shape={agent.q_table.shape}, dtype={agent.q_table.dtype}")

    state = np.array([1, 1], dtype=np.int64)
    chosen = agent.choose_action(state)
    td = agent.learn(state, chosen, reward=-0.1, next_state=(1, 2), done=False)
    td_goal = agent.learn((1, 2), 3, reward=100.0, next_state=(1, 3), done=True)
    new_eps = agent.decay_epsilon()
    print(
        f"Acción elegida={chosen}, TD paso={td:.4f}, TD meta={td_goal:.4f}, "
        f"nuevo epsilon={new_eps:.4f}"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_path = agent.save(Path(tmp_dir) / "demo_q_table")
        restored = QLearningAgent(maze_shape=(5, 5), n_actions=4)
        restored.load(saved_path)
        print(
            f"Guardado y cargado correctamente en {saved_path.name}; "
            f"tablas iguales={np.array_equal(agent.q_table, restored.q_table)}"
        )
