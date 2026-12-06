
"""Testes das regras estocasticas do SEIR e da protecao vacinal.

Executar na raiz do repositorio:
    python -m pytest tests/test_models.py -v

Testes deterministas (probabilidades 0 ou 1), propriedades matematicas,
validacao de entradas e reproducibilidade com sementes fixas.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import (
    GridConfig,
    HealthState,
    Neighborhood,
    SimulationConfig,
)
from src.models import infection_probability, step_seir


def make_config(
    *,
    beta=0.12,
    sigma=1 / 3,
    gamma=1 / 7,
    efficacy=0.85,
    neighborhood=Neighborhood.MOORE,
    periodic_boundary=True,
):
    """Configuracao de 24x24, compativel com as escalas espaciais padrao."""
    base = SimulationConfig()
    return replace(
        base,
        grid=GridConfig(
            rows=24,
            cols=24,
            neighborhood=neighborhood,
            periodic_boundary=periodic_boundary,
        ),
        disease=replace(
            base.disease,
            beta=beta,
            sigma=sigma,
            gamma=gamma,
        ),
        vaccination=replace(base.vaccination, efficacy=efficacy),
    )


def empty_grid():
    """Grade totalmente suscetivel."""
    return np.full(
        (24, 24),
        HealthState.SUSCEPTIBLE,
        dtype=np.int8,
    )


# ============================================================
# 1. PROBABILIDADE DE INFECCAO POR VIZINHANCA
# ============================================================

def test_zero_infectious_neighbors_have_zero_risk():
    counts = np.zeros((3, 4), dtype=np.int32)
    risk = infection_probability(counts, beta=1.0)
    np.testing.assert_array_equal(risk, np.zeros_like(counts))


@pytest.mark.parametrize(
    "neighbors,expected",
    [(0, 0.0), (1, 0.2), (2, 0.36), (3, 0.488)],
)
def test_independent_contact_formula(neighbors, expected):
    counts = np.array([[neighbors]], dtype=np.int32)
    risk = infection_probability(counts, beta=0.2)
    assert risk[0, 0] == pytest.approx(expected)


def test_risk_never_decreases_with_more_infectious_neighbors():
    counts = np.arange(9, dtype=np.int32).reshape(1, 9)
    risk = infection_probability(counts, beta=0.12)

    assert np.all(np.diff(risk[0]) >= 0)
    assert np.all((risk >= 0) & (risk <= 1))


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_extreme_transmission_probabilities(beta):
    counts = np.array([[0, 1, 2, 8]], dtype=np.int32)
    risk = infection_probability(counts, beta=beta)
    expected = np.array([[0, beta, beta, beta]], dtype=float)

    np.testing.assert_allclose(risk, expected)


def test_full_vaccine_efficacy_eliminates_risk_only_where_protected():
    counts = np.array([[2, 2], [1, 0]], dtype=np.int32)
    protected = np.array([[True, False], [True, False]])

    risk = infection_probability(
        counts,
        beta=0.5,
        protected_mask=protected,
        vaccine_efficacy=1.0,
    )

    np.testing.assert_allclose(risk, [[0, 0.75], [0, 0]])


def test_partial_vaccine_efficacy_reduces_per_contact_risk():
    counts = np.array([[2]], dtype=np.int32)
    protected = np.array([[True]])

    risk = infection_probability(
        counts,
        beta=0.4,
        protected_mask=protected,
        vaccine_efficacy=0.5,
    )

    assert risk[0, 0] == pytest.approx(1 - 0.8**2)


def test_zero_vaccine_efficacy_matches_no_vaccine():
    counts = np.array([[0, 1], [3, 5]], dtype=np.int32)
    protected = np.ones_like(counts, dtype=bool)

    vaccinated = infection_probability(
        counts,
        0.3,
        protected,
        vaccine_efficacy=0.0,
    )

    control = infection_probability(counts, 0.3)

    np.testing.assert_allclose(vaccinated, control)


@pytest.mark.parametrize(
    "beta",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_beta_rejected(beta):
    counts = np.zeros((2, 2), dtype=np.int32)

    with pytest.raises(ValueError):
        infection_probability(counts, beta)


@pytest.mark.parametrize(
    "efficacy",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_vaccine_efficacy_rejected(efficacy):
    counts = np.ones((2, 2), dtype=np.int32)
    protected = np.ones((2, 2), dtype=bool)

    with pytest.raises(ValueError):
        infection_probability(counts, 0.2, protected, efficacy)


@pytest.mark.parametrize(
    "counts",
    [
        np.array([1, 2], dtype=np.int32),
        np.array([[1.0, 2.0]]),
    ],
)
def test_infectious_counts_require_integer_2d_array(counts):
    with pytest.raises(TypeError):
        infection_probability(counts, 0.2)


def test_negative_neighbor_count_rejected():
    with pytest.raises(ValueError):
        infection_probability(
            np.array([[-1]], dtype=np.int32),
            0.2,
        )


@pytest.mark.parametrize(
    "protected",
    [
        np.ones((2, 2), dtype=np.int32),
        np.ones((3, 3), dtype=bool),
    ],
)
def test_invalid_protected_mask_rejected(protected):
    counts = np.ones((2, 2), dtype=np.int32)

    with pytest.raises(ValueError):
        infection_probability(
            counts,
            0.2,
            protected,
            0.85,
        )


# ============================================================
# 2. TRANSICOES DETERMINISTICAS DO MODELO SEIR
# ============================================================

@pytest.mark.parametrize(
    "neighborhood,expected",
    [
        (Neighborhood.MOORE, 8),
        (Neighborhood.VON_NEUMANN, 4),
    ],
)
def test_one_infectious_transmits_to_all_neighbors_when_beta_one(
    neighborhood,
    expected,
):
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=1.0,
        sigma=0.0,
        gamma=0.0,
        neighborhood=neighborhood,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
    )

    assert result.new_exposures == expected
    assert result.new_infectious == 0
    assert result.new_recoveries == 0
    assert result.states[12, 12] == HealthState.INFECTIOUS

    assert np.count_nonzero(
        result.states == HealthState.EXPOSED
    ) == expected


def test_beta_zero_prevents_all_new_exposures():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.0,
        sigma=1.0,
        gamma=0.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(12),
    )

    assert result.new_exposures == 0
    np.testing.assert_array_equal(result.states, grid)


def test_sigma_zero_keeps_exposed_individuals_exposed():
    grid = empty_grid()
    grid[5, 5] = HealthState.EXPOSED

    config = make_config(
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(1),
    )

    assert result.new_infectious == 0
    assert result.states[5, 5] == HealthState.EXPOSED


def test_sigma_one_progresses_all_existing_exposed():
    grid = empty_grid()
    grid[5:8, 5:8] = HealthState.EXPOSED

    config = make_config(
        beta=0.0,
        sigma=1.0,
        gamma=0.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(1),
    )

    assert result.new_infectious == 9
    assert np.all(
        grid[5:8, 5:8] == HealthState.EXPOSED
    )
    assert np.all(
        result.states[5:8, 5:8] == HealthState.INFECTIOUS
    )


def test_gamma_zero_prevents_recovery():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(1),
    )

    assert result.new_recoveries == 0
    assert result.states[12, 12] == HealthState.INFECTIOUS


def test_gamma_one_recovers_all_existing_infectious():
    grid = empty_grid()
    grid[5:8, 5:8] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.0,
        sigma=0.0,
        gamma=1.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(1),
    )

    assert result.new_recoveries == 9
    assert np.all(
        result.states[5:8, 5:8] == HealthState.RECOVERED
    )


def test_recovered_remain_recovered():
    grid = empty_grid()
    grid[6, 6] = HealthState.RECOVERED
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=1.0,
        sigma=1.0,
        gamma=1.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(1),
    )

    assert result.states[6, 6] == HealthState.RECOVERED
    assert not result.new_exposed_mask[6, 6]
    assert not result.new_infectious_mask[6, 6]
    assert not result.new_recovered_mask[6, 6]


# ============================================================
# 3. ATUALIZACAO SINCRONA E CONSERVACAO
# ============================================================

def test_synchronous_update_does_not_skip_compartments():
    grid = empty_grid()

    grid[12, 12] = HealthState.INFECTIOUS
    grid[5, 5] = HealthState.EXPOSED
    grid[20, 20] = HealthState.RECOVERED

    config = make_config(
        beta=1.0,
        sigma=1.0,
        gamma=1.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
    )

    assert result.new_exposures == 8
    assert result.new_infectious == 1
    assert result.new_recoveries == 1

    assert result.states[12, 12] == HealthState.RECOVERED
    assert result.states[5, 5] == HealthState.INFECTIOUS
    assert result.states[20, 20] == HealthState.RECOVERED
    assert result.states[11, 12] == HealthState.EXPOSED


def test_newly_infectious_cannot_transmit_in_same_step():
    grid = empty_grid()
    grid[12, 12] = HealthState.EXPOSED

    config = make_config(
        beta=1.0,
        sigma=1.0,
        gamma=0.0,
    )

    first = step_seir(
        grid,
        config,
        np.random.default_rng(7),
    )

    assert first.new_infectious == 1
    assert first.new_exposures == 0

    second = step_seir(
        first.states,
        config,
        np.random.default_rng(8),
    )

    assert second.new_exposures == 8


def test_infectious_can_transmit_on_day_of_recovery():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=1.0,
        sigma=0.0,
        gamma=1.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
    )

    assert result.new_exposures == 8
    assert result.new_recoveries == 1
    assert result.states[12, 12] == HealthState.RECOVERED


def test_total_population_and_event_accounting():
    grid = empty_grid()

    grid[1:5, 1:5] = HealthState.EXPOSED
    grid[10:14, 10:14] = HealthState.INFECTIOUS
    grid[18:22, 18:22] = HealthState.RECOVERED

    config = make_config()

    result = step_seir(
        grid,
        config,
        np.random.default_rng(123),
    )

    assert result.states.shape == grid.shape
    assert result.states.size == grid.size

    assert set(np.unique(result.states)).issubset(
        {0, 1, 2, 3}
    )

    assert np.count_nonzero(
        result.states == HealthState.SUSCEPTIBLE
    ) == (
        np.count_nonzero(grid == HealthState.SUSCEPTIBLE)
        - result.new_exposures
    )

    assert np.count_nonzero(
        result.states == HealthState.EXPOSED
    ) == (
        np.count_nonzero(grid == HealthState.EXPOSED)
        + result.new_exposures
        - result.new_infectious
    )

    assert np.count_nonzero(
        result.states == HealthState.INFECTIOUS
    ) == (
        np.count_nonzero(grid == HealthState.INFECTIOUS)
        + result.new_infectious
        - result.new_recoveries
    )

    assert np.count_nonzero(
        result.states == HealthState.RECOVERED
    ) == (
        np.count_nonzero(grid == HealthState.RECOVERED)
        + result.new_recoveries
    )


def test_event_masks_are_mutually_exclusive_and_correct():
    grid = empty_grid()

    grid[5:10, 5:10] = HealthState.EXPOSED
    grid[12:16, 12:16] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.8,
        sigma=0.7,
        gamma=0.6,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(22),
    )

    e = result.new_exposed_mask
    i = result.new_infectious_mask
    r = result.new_recovered_mask

    assert e.dtype == np.bool_
    assert i.dtype == np.bool_
    assert r.dtype == np.bool_

    assert not np.any(e & i)
    assert not np.any(e & r)
    assert not np.any(i & r)

    assert np.all(
        grid[e] == HealthState.SUSCEPTIBLE
    )
    assert np.all(
        grid[i] == HealthState.EXPOSED
    )
    assert np.all(
        grid[r] == HealthState.INFECTIOUS
    )

    assert np.all(
        result.states[e] == HealthState.EXPOSED
    )
    assert np.all(
        result.states[i] == HealthState.INFECTIOUS
    )
    assert np.all(
        result.states[r] == HealthState.RECOVERED
    )


def test_step_does_not_modify_input_grid():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    original = grid.copy()

    step_seir(
        grid,
        make_config(beta=1),
        np.random.default_rng(7),
    )

    np.testing.assert_array_equal(grid, original)


def test_reproducibility_with_same_seed():
    grid = empty_grid()

    grid[4:7, 4:7] = HealthState.EXPOSED
    grid[12:17, 12:17] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.24,
        sigma=0.39,
        gamma=0.18,
    )

    first = step_seir(
        grid,
        config,
        np.random.default_rng(2026),
    )

    second = step_seir(
        grid,
        config,
        np.random.default_rng(2026),
    )

    np.testing.assert_array_equal(
        first.states,
        second.states,
    )

    np.testing.assert_array_equal(
        first.new_exposed_mask,
        second.new_exposed_mask,
    )

    np.testing.assert_array_equal(
        first.new_infectious_mask,
        second.new_infectious_mask,
    )

    np.testing.assert_array_equal(
        first.new_recovered_mask,
        second.new_recovered_mask,
    )


# ============================================================
# 4. INTEGRACAO DA PROTECAO VACINAL
# ============================================================

def test_full_protection_blocks_new_exposures_but_not_disease_progression():
    grid = empty_grid()

    grid[12, 12] = HealthState.INFECTIOUS
    grid[5, 5] = HealthState.EXPOSED

    config = make_config(
        beta=1.0,
        sigma=1.0,
        gamma=1.0,
        efficacy=1.0,
    )

    protected = np.ones(
        grid.shape,
        dtype=bool,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
        protected_mask=protected,
    )

    assert result.new_exposures == 0
    assert result.new_infectious == 1
    assert result.new_recoveries == 1

    assert result.states[5, 5] == HealthState.INFECTIOUS
    assert result.states[12, 12] == HealthState.RECOVERED


def test_only_protected_susceptibles_avoid_deterministic_exposure():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    protected = np.zeros(
        grid.shape,
        dtype=bool,
    )

    protected[11, 12] = True

    config = make_config(
        beta=1.0,
        sigma=0.0,
        gamma=0.0,
        efficacy=1.0,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
        protected_mask=protected,
    )

    assert result.new_exposures == 7

    assert (
        result.states[11, 12]
        == HealthState.SUSCEPTIBLE
    )

    assert (
        result.states[13, 12]
        == HealthState.EXPOSED
    )


def test_zero_efficacy_gives_same_outcome_for_same_seed():
    grid = empty_grid()
    grid[12, 12] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.45,
        efficacy=0.0,
    )

    protected = np.ones(
        grid.shape,
        dtype=bool,
    )

    vaccinated = step_seir(
        grid,
        config,
        np.random.default_rng(99),
        protected,
    )

    control = step_seir(
        grid,
        config,
        np.random.default_rng(99),
        None,
    )

    np.testing.assert_array_equal(
        vaccinated.states,
        control.states,
    )


def test_partial_protection_never_increases_exposures_with_same_draws():
    grid = empty_grid()

    grid[5, 5] = HealthState.INFECTIOUS
    grid[12, 12] = HealthState.INFECTIOUS
    grid[19, 19] = HealthState.INFECTIOUS

    config = make_config(
        beta=0.6,
        efficacy=0.5,
    )

    protected = np.ones(
        grid.shape,
        dtype=bool,
    )

    vaccinated = step_seir(
        grid,
        config,
        np.random.default_rng(34),
        protected,
    )

    control = step_seir(
        grid,
        config,
        np.random.default_rng(34),
        None,
    )

    assert np.all(
        vaccinated.new_exposed_mask
        <= control.new_exposed_mask
    )


# ============================================================
# 5. VALIDACAO DAS ENTRADAS DO PASSO SEIR
# ============================================================

def test_wrong_state_shape_rejected():
    with pytest.raises(ValueError):
        step_seir(
            np.zeros((10, 10), dtype=np.int8),
            make_config(),
            np.random.default_rng(1),
        )


def test_float_state_grid_rejected():
    with pytest.raises(TypeError):
        step_seir(
            np.zeros((24, 24), dtype=float),
            make_config(),
            np.random.default_rng(1),
        )


@pytest.mark.parametrize(
    "invalid_code",
    [-1, 4, 9],
)
def test_invalid_state_code_rejected(invalid_code):
    grid = empty_grid()
    grid[5, 5] = invalid_code

    with pytest.raises(ValueError):
        step_seir(
            grid,
            make_config(),
            np.random.default_rng(1),
        )


def test_wrong_rng_rejected():
    with pytest.raises(TypeError):
        step_seir(
            empty_grid(),
            make_config(),
            42,
        )


def test_wrong_config_rejected():
    with pytest.raises(TypeError):
        step_seir(
            empty_grid(),
            {},
            np.random.default_rng(1),
        )


@pytest.mark.parametrize(
    "protected",
    [
        np.ones((24, 24), dtype=np.int8),
        np.ones((23, 24), dtype=bool),
    ],
)
def test_step_rejects_invalid_protection_mask(protected):
    with pytest.raises(ValueError):
        step_seir(
            empty_grid(),
            make_config(),
            np.random.default_rng(1),
            protected_mask=protected,
        )


def test_open_boundary_transmission_has_three_exposed_at_corner():
    grid = empty_grid()
    grid[0, 0] = HealthState.INFECTIOUS

    config = make_config(
        beta=1.0,
        sigma=0.0,
        gamma=0.0,
        periodic_boundary=False,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
    )

    assert result.new_exposures == 3

    assert (
        result.states[23, 23]
        == HealthState.SUSCEPTIBLE
    )


def test_periodic_boundary_transmission_wraps_at_corner():
    grid = empty_grid()
    grid[0, 0] = HealthState.INFECTIOUS

    config = make_config(
        beta=1.0,
        sigma=0.0,
        gamma=0.0,
        periodic_boundary=True,
    )

    result = step_seir(
        grid,
        config,
        np.random.default_rng(42),
    )

    assert result.new_exposures == 8

    assert (
        result.states[23, 23]
        == HealthState.EXPOSED
    )
