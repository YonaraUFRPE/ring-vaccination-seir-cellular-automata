
"""Analise espacial do SEIR por contagem de caixas (box-counting).

Uma estimativa em grade finita NAO prova que um padrao seja fractal. Este
modulo registra escalas, contagens de caixas, R2 e qualidade do ajuste.

A fronteira ativa consiste em celulas E/I que possuem ao menos um vizinho
que NAO esta em E/I. Usa-se a mesma topologia configurada para a grade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.signal import convolve2d

from .config import HealthState, Neighborhood, SimulationConfig
from .grid import neighborhood_kernel


@dataclass(frozen=True, slots=True)
class BoxCountingResult:
    """Resultado do ajuste log N(s) versus log(1/s)."""

    dimension: float
    r_squared: float
    box_sizes: tuple[int, ...]
    box_counts: tuple[int, ...]
    scales_used: int
    occupied_cells: int
    status: str


def active_frontier(
    active_mask: np.ndarray,
    neighborhood: Neighborhood = Neighborhood.MOORE,
    periodic_boundary: bool = True,
) -> np.ndarray:
    """Mascara da fronteira INTERNA da regiao ativa (E ou I).

    Uma celula pertence a fronteira se ela estiver ativa e tiver ao
    menos um vizinho nao ativo. Nas bordas abertas, o exterior e inativo;
    nas bordas periodicas, o lado oposto da grade e adjacente.
    """
    active = np.asarray(active_mask)

    if active.ndim != 2 or active.dtype != np.bool_:
        raise ValueError(
            "active_mask deve ser uma matriz booleana 2D."
        )

    kernel = neighborhood_kernel(neighborhood)

    neighbors = convolve2d(
        active.astype(np.int32),
        kernel,
        mode="same",
        boundary="wrap" if periodic_boundary else "fill",
        fillvalue=0,
    )

    return active & (neighbors < int(kernel.sum()))


def spatial_mask(
    states: np.ndarray,
    kind: str = "frontier",
    neighborhood: Neighborhood = Neighborhood.MOORE,
    periodic_boundary: bool = True,
) -> np.ndarray:
    """Extrai um conjunto espacial de uma grade SEIR.

    kind:
        frontier: fronteira interna das celulas E/I.
        active: todas as celulas E/I.
        infectious: somente celulas I.
        ever_infected: E, I ou R (infeccao acumulada).
    """
    arr = np.asarray(states)

    if (
        arr.ndim != 2
        or not np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            "states deve ser uma matriz 2D de inteiros SEIR."
        )

    if np.any(
        (arr < HealthState.SUSCEPTIBLE)
        | (arr > HealthState.RECOVERED)
    ):
        raise ValueError(
            "states contem codigos SEIR invalidos."
        )

    if kind == "infectious":
        return arr == HealthState.INFECTIOUS

    if kind == "ever_infected":
        return arr != HealthState.SUSCEPTIBLE

    active = (
        (arr == HealthState.EXPOSED)
        | (arr == HealthState.INFECTIOUS)
    )

    if kind == "active":
        return active

    if kind == "frontier":
        return active_frontier(
            active,
            neighborhood,
            periodic_boundary,
        )

    raise ValueError(
        "kind deve ser 'frontier', 'active', "
        "'infectious' ou 'ever_infected'."
    )


def count_occupied_boxes(
    mask: np.ndarray,
    box_size: int,
) -> int:
    """Conta caixas com pelo menos um pixel verdadeiro.

    A grade e particionada a partir do canto superior esquerdo.
    Se necessario, as bordas sao completadas com celulas falsas.
    """
    binary = np.asarray(mask)

    if binary.ndim != 2 or binary.dtype != np.bool_:
        raise ValueError(
            "mask deve ser uma matriz booleana 2D."
        )

    if (
        isinstance(box_size, bool)
        or not isinstance(box_size, (int, np.integer))
        or box_size < 1
    ):
        raise ValueError(
            "box_size deve ser um inteiro positivo."
        )

    height, width = binary.shape

    if height == 0 or width == 0:
        raise ValueError(
            "mask nao pode ter dimensoes vazias."
        )

    padding = (
        (0, (-height) % box_size),
        (0, (-width) % box_size),
    )

    padded = np.pad(
        binary,
        padding,
        mode="constant",
        constant_values=False,
    )

    nh, nw = padded.shape

    blocks = padded.reshape(
        nh // box_size,
        box_size,
        nw // box_size,
        box_size,
    )

    return int(
        blocks.any(axis=(1, 3)).sum()
    )


def estimate_box_dimension(
    mask: np.ndarray,
    box_sizes: tuple[int, ...] = (
        2, 4, 5, 8, 10, 16, 20
    ),
    min_valid_scales: int = 4,
) -> BoxCountingResult:
    """Estima a inclinacao de log N(s) versus log(1/s).

    N(s) e o numero de caixas ocupadas usando caixas s x s.
    A inclinacao estima uma dimensao em escala finita.

    Status 'ok' significa somente que o ajuste foi calculado
    com R2 >= 0.95. Nao comprova fractalidade.
    """
    binary = np.asarray(mask)

    if binary.ndim != 2 or binary.dtype != np.bool_:
        raise ValueError(
            "mask deve ser uma matriz booleana 2D."
        )

    if min(binary.shape) == 0:
        raise ValueError(
            "mask nao pode ter dimensoes vazias."
        )

    if not box_sizes:
        raise ValueError(
            "box_sizes nao pode ser vazio."
        )

    if (
        any(
            isinstance(s, bool)
            or not isinstance(s, (int, np.integer))
            or s < 1
            for s in box_sizes
        )
        or len(set(box_sizes)) != len(box_sizes)
        or tuple(sorted(box_sizes)) != tuple(box_sizes)
    ):
        raise ValueError(
            "box_sizes deve ser crescente, unico e positivo."
        )

    if (
        isinstance(min_valid_scales, bool)
        or not isinstance(min_valid_scales, int)
        or min_valid_scales < 3
    ):
        raise ValueError(
            "min_valid_scales deve ser um inteiro >= 3."
        )

    selected = tuple(
        int(s)
        for s in box_sizes
        if s <= min(binary.shape)
    )

    counts = tuple(
        count_occupied_boxes(binary, s)
        for s in selected
    )

    pixels = int(
        np.count_nonzero(binary)
    )

    n_scales = len(selected)

    def result(
        dimension: float,
        r2: float,
        status: str,
    ) -> BoxCountingResult:
        return BoxCountingResult(
            dimension=dimension,
            r_squared=r2,
            box_sizes=selected,
            box_counts=counts,
            scales_used=n_scales,
            occupied_cells=pixels,
            status=status,
        )

    if pixels == 0:
        return result(
            float("nan"),
            float("nan"),
            "empty",
        )

    if n_scales < min_valid_scales:
        return result(
            float("nan"),
            float("nan"),
            "insufficient_scales",
        )

    if len(set(counts)) < 2:
        return result(
            float("nan"),
            float("nan"),
            "constant_box_count",
        )

    # Regressao linear em escala logaritmica.
    x = np.log(
        1.0 / np.asarray(selected, dtype=float)
    )

    y = np.log(
        np.asarray(counts, dtype=float)
    )

    slope, intercept = np.polyfit(
        x,
        y,
        deg=1,
    )

    fitted = slope * x + intercept

    residual = float(
        np.sum((y - fitted) ** 2)
    )

    total = float(
        np.sum((y - np.mean(y)) ** 2)
    )

    r2 = 1.0 - residual / total

    if not -1e-10 <= slope <= 2.0 + 1e-10:
        status = "outside_2d_range"

    elif r2 < 0.95:
        status = "weak_fit"

    else:
        status = "ok"

    return result(
        float(slope),
        float(r2),
        status,
    )


def analyze_snapshots(
    snapshots: Mapping[int, np.ndarray],
    config: SimulationConfig,
    kind: str = "frontier",
) -> pd.DataFrame:
    """Calcula a dimensao dos mapas salvos pela simulacao.

    Exemplo:
        result = run_simulation(
            config,
            snapshot_days=(0, 10, 20, 40),
        )

        df = analyze_snapshots(
            result.snapshots,
            config,
            kind="frontier",
        )

    Cada linha registra as contagens por escala para auditoria.
    """
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            "config deve ser SimulationConfig."
        )

    records: list[
        dict[str, int | float | str]
    ] = []

    expected_shape = (
        config.grid.rows,
        config.grid.cols,
    )

    for day, states in sorted(snapshots.items()):

        if (
            isinstance(day, bool)
            or not isinstance(day, int)
            or day < 0
        ):
            raise ValueError(
                "Dias devem ser inteiros >= 0."
            )

        if np.asarray(states).shape != expected_shape:
            raise ValueError(
                f"Snapshot do dia {day} "
                f"deve ter formato {expected_shape}."
            )

        mask = spatial_mask(
            states,
            kind=kind,
            neighborhood=config.grid.neighborhood,
            periodic_boundary=config.grid.periodic_boundary,
        )

        estimate = estimate_box_dimension(
            mask,
            box_sizes=config.spatial.box_sizes,
            min_valid_scales=config.spatial.min_valid_scales,
        )

        record: dict[
            str, int | float | str
        ] = {
            "day": day,
            "pattern": kind,
            "occupied_cells": estimate.occupied_cells,
            "dimension_boxcount": estimate.dimension,
            "r_squared": estimate.r_squared,
            "valid_scales": estimate.scales_used,
            "fit_status": estimate.status,
        }

        for size, count in zip(
            estimate.box_sizes,
            estimate.box_counts,
        ):
            record[f"boxes_{size}"] = count

        records.append(record)

    return pd.DataFrame.from_records(records)
