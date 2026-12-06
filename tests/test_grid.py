
"""Testes da grade espacial, vizinhancas e candidatos a vacinacao.

Executar na raiz do repositorio:
    python -m pytest tests/test_grid.py -v

Estes testes verificam geometria e inicializacao; nao avaliam eficacia
vacinal nem constituem resultados da pesquisa.
"""

import numpy as np
import pytest

from src.config import (
    DiseaseConfig,
    GridConfig,
    HealthState,
    Neighborhood,
    SimulationConfig,
    SpatialAnalysisConfig,
)
from src.grid import (
    count_infectious_neighbors,
    initialize_grid,
    neighborhood_kernel,
    ring_candidate_mask,
)


def small_config(
    *,
    initial_infectious=7,
    initial_exposed=5,
    initial_placement="random",
):
    """Configuracao pequena compativel com as escalas espaciais."""

    return SimulationConfig(
        grid=GridConfig(rows=12, cols=12),
        disease=DiseaseConfig(
            initial_infectious=initial_infectious,
            initial_exposed=initial_exposed,
            initial_placement=initial_placement,
        ),
        spatial=SpatialAnalysisConfig(
            box_sizes=(1, 2, 3, 4, 6, 12),
            min_valid_scales=4,
        ),
    )


# ============================================================
# 1. KERNELS DAS VIZINHANCAS
# ============================================================

def test_moore_kernel():
    """Moore deve possuir oito vizinhos."""

    kernel = neighborhood_kernel(Neighborhood.MOORE)

    assert kernel.shape == (3, 3)
    assert kernel[1, 1] == 0
    assert np.count_nonzero(kernel) == 8
    assert kernel.sum() == 8


def test_von_neumann_kernel():
    """Von Neumann deve possuir quatro vizinhos ortogonais."""

    kernel = neighborhood_kernel(Neighborhood.VON_NEUMANN)

    expected = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ])

    np.testing.assert_array_equal(kernel, expected)

    assert kernel.sum() == 4


def test_invalid_kernel():
    """Rejeita uma vizinhanca desconhecida."""

    with pytest.raises(ValueError):
        neighborhood_kernel("invalid")


# ============================================================
# 2. INICIALIZACAO DA POPULACAO
# ============================================================

def test_default_initial_population():
    """Verifica a populacao inicial padrao."""

    config = SimulationConfig()

    grid = initialize_grid(
        config,
        np.random.default_rng(42),
    )

    assert grid.shape == (80, 80)
    assert np.issubdtype(grid.dtype, np.integer)

    assert np.count_nonzero(
        grid == HealthState.INFECTIOUS
    ) == 8

    assert np.count_nonzero(
        grid == HealthState.EXPOSED
    ) == 0

    assert np.count_nonzero(
        grid == HealthState.SUSCEPTIBLE
    ) == 6392

    assert np.count_nonzero(
        grid == HealthState.RECOVERED
    ) == 0


def test_initial_exposed_and_infectious_do_not_overlap():
    """Expostos e infecciosos devem ocupar celulas distintas."""

    config = small_config()

    grid = initialize_grid(
        config,
        np.random.default_rng(123),
    )

    assert grid.size == config.grid.population

    assert np.count_nonzero(
        grid == HealthState.INFECTIOUS
    ) == 7

    assert np.count_nonzero(
        grid == HealthState.EXPOSED
    ) == 5

    assert np.count_nonzero(
        grid == HealthState.SUSCEPTIBLE
    ) == 132

    assert set(np.unique(grid)).issubset(
        {0, 1, 2, 3}
    )


def test_empty_initial_infections():
    """Uma populacao sem casos iniciais permanece suscetivel."""

    config = small_config(
        initial_infectious=0,
        initial_exposed=0,
    )

    grid = initialize_grid(
        config,
        np.random.default_rng(42),
    )

    assert np.all(
        grid == HealthState.SUSCEPTIBLE
    )


def test_initial_grid_reproducible_with_same_seed():
    """A mesma semente deve reproduzir a grade inicial."""

    config = small_config()

    first = initialize_grid(
        config,
        np.random.default_rng(125),
    )

    second = initialize_grid(
        config,
        np.random.default_rng(125),
    )

    np.testing.assert_array_equal(
        first,
        second,
    )


def test_initial_grid_differs_with_other_seed():
    """Sementes diferentes devem produzir configuracoes distintas."""

    config = small_config()

    first = initialize_grid(
        config,
        np.random.default_rng(125),
    )

    second = initialize_grid(
        config,
        np.random.default_rng(126),
    )

    assert not np.array_equal(
        first,
        second,
    )


def test_central_cluster_starts_in_center():
    """Verifica a inicializacao concentrada no centro."""

    config = small_config(
        initial_infectious=4,
        initial_exposed=0,
        initial_placement="central_cluster",
    )

    grid = initialize_grid(
        config,
        np.random.default_rng(42),
    )

    locations = set(
        map(
            tuple,
            np.argwhere(
                grid == HealthState.INFECTIOUS
            ),
        )
    )

    assert locations == {
        (5, 5),
        (5, 6),
        (6, 5),
        (6, 6),
    }


def test_initialization_requires_numpy_generator():
    """A inicializacao exige um gerador aleatorio valido."""

    with pytest.raises(TypeError):
        initialize_grid(
            SimulationConfig(),
            42,
        )


# ============================================================
# 3. CONTAGEM DE VIZINHOS INFECCIOSOS
# ============================================================

def test_single_infectious_moore_periodic():
    """Moore toroidal conecta as bordas opostas."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[0, 0] = HealthState.INFECTIOUS

    counts = count_infectious_neighbors(
        grid,
        Neighborhood.MOORE,
        periodic_boundary=True,
    )

    assert counts.sum() == 8

    assert counts[0, 0] == 0
    assert counts[6, 6] == 1
    assert counts[6, 0] == 1
    assert counts[0, 6] == 1
    assert counts[1, 1] == 1


def test_single_infectious_moore_open_boundary():
    """Sem contorno toroidal, o canto tem tres vizinhos."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[0, 0] = HealthState.INFECTIOUS

    counts = count_infectious_neighbors(
        grid,
        Neighborhood.MOORE,
        periodic_boundary=False,
    )

    assert counts.sum() == 3

    assert counts[0, 0] == 0
    assert counts[0, 1] == 1
    assert counts[1, 0] == 1
    assert counts[1, 1] == 1
    assert counts[6, 6] == 0


def test_single_infectious_von_neumann_periodic():
    """Von Neumann toroidal considera quatro direcoes."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[0, 0] = HealthState.INFECTIOUS

    counts = count_infectious_neighbors(
        grid,
        Neighborhood.VON_NEUMANN,
        periodic_boundary=True,
    )

    assert counts.sum() == 4

    assert counts[6, 0] == 1
    assert counts[0, 6] == 1
    assert counts[1, 1] == 0
    assert counts[0, 0] == 0


def test_single_infectious_von_neumann_open_boundary():
    """No canto aberto existem apenas dois vizinhos ortogonais."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[0, 0] = HealthState.INFECTIOUS

    counts = count_infectious_neighbors(
        grid,
        Neighborhood.VON_NEUMANN,
        periodic_boundary=False,
    )

    assert counts.sum() == 2

    assert counts[0, 1] == 1
    assert counts[1, 0] == 1
    assert counts[1, 1] == 0


def test_exposed_and_recovered_are_not_infectious():
    """Somente individuos I contribuem para a transmissao."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[3, 3] = HealthState.EXPOSED
    grid[3, 4] = HealthState.RECOVERED

    counts = count_infectious_neighbors(grid)

    assert not counts.any()


def test_multiple_infectious_neighbors_count_adds():
    """Uma celula pode possuir mais de um vizinho infeccioso."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[2, 3] = HealthState.INFECTIOUS
    grid[4, 3] = HealthState.INFECTIOUS

    counts = count_infectious_neighbors(
        grid,
        Neighborhood.MOORE,
        periodic_boundary=False,
    )

    assert counts[3, 3] == 2
    assert counts[2, 3] == 0


@pytest.mark.parametrize(
    "neighborhood",
    list(Neighborhood),
)
@pytest.mark.parametrize(
    "periodic",
    [True, False],
)
def test_neighbor_counts_match_independent_reference(
    neighborhood,
    periodic,
):
    """Compara todas as celulas com uma contagem explicita independente."""

    grid = np.zeros((7, 9), dtype=np.int8)

    grid[0, 0] = HealthState.INFECTIOUS
    grid[3, 4] = HealthState.INFECTIOUS
    grid[6, 8] = HealthState.INFECTIOUS

    grid[2, 4] = HealthState.EXPOSED
    grid[4, 4] = HealthState.RECOVERED

    actual = count_infectious_neighbors(
        grid,
        neighborhood,
        periodic_boundary=periodic,
    )

    expected = np.zeros_like(actual)

    rows, cols = grid.shape

    for row in range(rows):
        for col in range(cols):

            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):

                    if dr == 0 and dc == 0:
                        continue

                    if (
                        neighborhood == Neighborhood.VON_NEUMANN
                        and abs(dr) + abs(dc) != 1
                    ):
                        continue

                    rr = row + dr
                    cc = col + dc

                    if periodic:
                        rr %= rows
                        cc %= cols

                    elif not (
                        0 <= rr < rows
                        and 0 <= cc < cols
                    ):
                        continue

                    expected[row, col] += (
                        grid[rr, cc]
                        == HealthState.INFECTIOUS
                    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_infectious_count_does_not_modify_grid():
    """A contagem nao pode alterar a populacao original."""

    grid = np.zeros((7, 7), dtype=np.int8)

    grid[3, 3] = HealthState.INFECTIOUS

    original = grid.copy()

    count_infectious_neighbors(grid)

    np.testing.assert_array_equal(
        grid,
        original,
    )


def test_infectious_count_rejects_non_2d_input():
    """Entradas unidimensionais devem ser rejeitadas."""

    with pytest.raises(ValueError):
        count_infectious_neighbors(
            np.zeros(8, dtype=np.int8)
        )


# ============================================================
# 4. ANEIS DE VACINACAO
# ============================================================

@pytest.mark.parametrize(
    "neighborhood,radius,expected_count",
    [
        (Neighborhood.MOORE, 1, 8),
        (Neighborhood.MOORE, 2, 24),
        (Neighborhood.VON_NEUMANN, 1, 4),
        (Neighborhood.VON_NEUMANN, 2, 12),
    ],
)
def test_ring_sizes_at_center(
    neighborhood,
    radius,
    expected_count,
):
    """Verifica os tamanhos geometricos dos aneis."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[4, 4] = True

    ring = ring_candidate_mask(
        detected,
        radius,
        neighborhood,
        periodic_boundary=False,
    )

    assert ring.dtype == np.bool_

    assert np.count_nonzero(
        ring
    ) == expected_count

    assert not ring[4, 4]


def test_ring_moore_wraps_around_corner():
    """O anel Moore deve atravessar as bordas do toro."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[0, 0] = True

    ring = ring_candidate_mask(
        detected,
        1,
        Neighborhood.MOORE,
        periodic_boundary=True,
    )

    assert ring.sum() == 8

    assert ring[8, 8]
    assert ring[8, 0]
    assert ring[0, 8]

    assert not ring[0, 0]


def test_ring_von_neumann_wraps_without_diagonals():
    """Von Neumann nao inclui diagonais, mesmo no toro."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[0, 0] = True

    ring = ring_candidate_mask(
        detected,
        1,
        Neighborhood.VON_NEUMANN,
        periodic_boundary=True,
    )

    assert ring.sum() == 4

    assert ring[8, 0]
    assert ring[0, 8]

    assert not ring[8, 8]


@pytest.mark.parametrize(
    "neighborhood,expected_count",
    [
        (Neighborhood.MOORE, 8),
        (Neighborhood.VON_NEUMANN, 5),
    ],
)
def test_ring_at_open_corner_radius_two(
    neighborhood,
    expected_count,
):
    """A borda aberta deve limitar o tamanho do anel."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[0, 0] = True

    ring = ring_candidate_mask(
        detected,
        2,
        neighborhood,
        periodic_boundary=False,
    )

    assert ring.sum() == expected_count

    assert not ring[8, 8]


def test_overlapping_rings_do_not_duplicate_candidates():
    """A intersecao entre aneis nao duplica individuos."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[4, 4] = True
    detected[4, 5] = True

    ring = ring_candidate_mask(
        detected,
        1,
        Neighborhood.MOORE,
        periodic_boundary=False,
    )

    assert ring.sum() == 10

    assert not np.any(
        ring & detected
    )


def test_ring_without_detected_cases_is_empty():
    """Sem casos detectados, nao existem candidatos ao anel."""

    detected = np.zeros((9, 9), dtype=bool)

    assert not ring_candidate_mask(
        detected,
        2,
    ).any()


def test_ring_radius_zero_is_empty():
    """Raio zero nao inclui nenhum vizinho."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[4, 4] = True

    assert not ring_candidate_mask(
        detected,
        0,
    ).any()


def test_ring_does_not_modify_detection_mask():
    """A selecao de candidatos nao altera as deteccoes."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[4, 4] = True

    original = detected.copy()

    ring_candidate_mask(
        detected,
        2,
    )

    np.testing.assert_array_equal(
        detected,
        original,
    )


@pytest.mark.parametrize(
    "radius",
    [-1, 1.5, True],
)
def test_invalid_ring_radius(radius):
    """Raios negativos, fracionarios ou booleanos sao invalidos."""

    detected = np.zeros((9, 9), dtype=bool)

    with pytest.raises(ValueError):
        ring_candidate_mask(
            detected,
            radius,
        )


@pytest.mark.parametrize(
    "invalid_mask",
    [
        np.zeros((9, 9), dtype=np.int8),
        np.zeros(9, dtype=bool),
        np.zeros((2, 2, 2), dtype=bool),
    ],
)
def test_invalid_detection_mask(invalid_mask):
    """A mascara de deteccao precisa ser booleana e bidimensional."""

    with pytest.raises(ValueError):
        ring_candidate_mask(
            invalid_mask,
            1,
        )


def test_invalid_ring_neighborhood():
    """Uma geometria desconhecida deve ser rejeitada."""

    detected = np.zeros((9, 9), dtype=bool)

    detected[4, 4] = True

    with pytest.raises(ValueError):
        ring_candidate_mask(
            detected,
            1,
            "invalid",
        )
