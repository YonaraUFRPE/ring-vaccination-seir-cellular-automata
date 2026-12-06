
"""Operacoes espaciais para o automato celular SEIR bidimensional.

Projeto: Vacinacao em anel versus vacinacao aleatoria.

Cada celula representa um individuo fixo. As condicoes de contorno podem ser
periodicas (toro) ou abertas. Este modulo nao executa a dinamica temporal.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

from .config import HealthState, Neighborhood, SimulationConfig


def neighborhood_kernel(neighborhood: Neighborhood) -> np.ndarray:
    """Retorna um kernel 3x3 sem a celula central."""
    if neighborhood == Neighborhood.MOORE:
        return np.array(
            [[1, 1, 1],
             [1, 0, 1],
             [1, 1, 1]],
            dtype=np.int32,
        )

    if neighborhood == Neighborhood.VON_NEUMANN:
        return np.array(
            [[0, 1, 0],
             [1, 0, 1],
             [0, 1, 0]],
            dtype=np.int32,
        )

    raise ValueError(f"Vizinhanca nao reconhecida: {neighborhood!r}")


def initialize_grid(
    config: SimulationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cria uma grade S/E/I sem sobreposicao de casos iniciais.

    central_cluster: posiciona casos proximos ao centro;
        empates de distancia sao resolvidos aleatoriamente.

    random: sorteia posicoes em toda a grade.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng deve ser criado com numpy.random.default_rng(seed)."
        )

    rows, cols = config.grid.rows, config.grid.cols
    disease = config.disease

    count_i = disease.initial_infectious
    count_e = disease.initial_exposed
    n = rows * cols

    if count_i + count_e > n:
        raise ValueError(
            "A quantidade inicial de E e I excede a populacao."
        )

    states = np.full(
        (rows, cols),
        HealthState.SUSCEPTIBLE,
        dtype=np.int8,
    )

    if count_i + count_e == 0:
        return states

    if disease.initial_placement == "random":
        locations = rng.permutation(n)

    elif disease.initial_placement == "central_cluster":
        rr, cc = np.indices((rows, cols))

        distance2 = (
            (rr - (rows - 1) / 2.0) ** 2
            + (cc - (cols - 1) / 2.0) ** 2
        )

        locations = np.lexsort(
            (rng.random(n), distance2.ravel())
        )

    else:
        raise ValueError(
            f"Posicionamento inicial invalido: "
            f"{disease.initial_placement}"
        )

    flat = states.ravel()

    flat[locations[:count_i]] = HealthState.INFECTIOUS

    flat[
        locations[count_i:count_i + count_e]
    ] = HealthState.EXPOSED

    return states


def count_infectious_neighbors(
    states: np.ndarray,
    neighborhood: Neighborhood = Neighborhood.MOORE,
    periodic_boundary: bool = True,
) -> np.ndarray:
    """Conta vizinhos infecciosos para todas as celulas.

    A propria celula nao participa da contagem.

    Quando periodic_boundary=True, os extremos opostos
    da grade sao considerados adjacentes.
    """
    states = np.asarray(states)

    if states.ndim != 2:
        raise ValueError(
            "states deve ser uma matriz bidimensional."
        )

    infected = (
        states == HealthState.INFECTIOUS
    ).astype(np.int32)

    boundary = "wrap" if periodic_boundary else "fill"

    return convolve2d(
        infected,
        neighborhood_kernel(neighborhood),
        mode="same",
        boundary=boundary,
        fillvalue=0,
    )


def ring_candidate_mask(
    detected_mask: np.ndarray,
    radius: int,
    neighborhood: Neighborhood = Neighborhood.MOORE,
    periodic_boundary: bool = True,
) -> np.ndarray:
    """Identifica posicoes em aneis ao redor de casos detectados.

    Moore: distancia de Chebyshev <= radius.
    Von Neumann: distancia de Manhattan <= radius.

    As celulas centrais detectadas sao excluidas.

    Este metodo apenas identifica candidatos espaciais.
    A elegibilidade vacinal, a distribuicao de doses e
    a eficacia da vacina pertencem ao modulo vaccination.py.
    """
    detected = np.asarray(detected_mask)

    if detected.ndim != 2 or detected.dtype != np.bool_:
        raise ValueError(
            "detected_mask deve ser uma matriz booleana 2D."
        )

    if (
        isinstance(radius, bool)
        or not isinstance(radius, int)
        or radius < 0
    ):
        raise ValueError(
            "radius deve ser um inteiro nao negativo."
        )

    if radius == 0 or not detected.any():
        return np.zeros_like(detected, dtype=bool)

    offset = np.arange(-radius, radius + 1)

    dr, dc = np.meshgrid(
        offset, offset, indexing="ij"
    )

    if neighborhood == Neighborhood.MOORE:
        footprint = (
            np.maximum(np.abs(dr), np.abs(dc)) <= radius
        )

    elif neighborhood == Neighborhood.VON_NEUMANN:
        footprint = (
            np.abs(dr) + np.abs(dc) <= radius
        )

    else:
        raise ValueError(
            f"Vizinhanca nao reconhecida: {neighborhood!r}"
        )

    footprint[radius, radius] = False

    boundary = "wrap" if periodic_boundary else "fill"

    covered = convolve2d(
        detected.astype(np.int32),
        footprint.astype(np.int32),
        mode="same",
        boundary=boundary,
        fillvalue=0,
    ) > 0

    return covered & ~detected
