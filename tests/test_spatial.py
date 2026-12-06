
"""Testes da analise espacial e do box-counting em grade SEIR finita.

Executar na raiz do repositorio:
    python -m pytest tests/test_spatial.py -v

IMPORTANTE: bom ajuste log-log nao comprova fractalidade nem
similaridade exata; os testes validam apenas o estimador implementado.
"""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from src.config import (
    GridConfig,
    HealthState,
    Neighborhood,
    SimulationConfig,
)
from src.simulation import run_simulation
from src.spatial import (
    BoxCountingResult,
    active_frontier,
    analyze_snapshots,
    count_occupied_boxes,
    estimate_box_dimension,
    spatial_mask,
)


SCALES = (2, 4, 5, 8, 10, 16, 20)


def seir_grid(shape=(9, 9)):
    """Matriz de suscetiveis, sem casos iniciais."""
    return np.full(shape, HealthState.SUSCEPTIBLE, dtype=np.int8)


def simulation_config(days=6, seed=42):
    """Configuracao curta, mantendo as escalas espaciais padrao."""
    return replace(
        SimulationConfig(),
        grid=GridConfig(rows=24, cols=24),
        days=days,
        seed=seed,
    )


# ============================================================
# 1. FRONTEIRA INTERNA DE CELULAS ATIVAS (E/I)
# ============================================================

@pytest.mark.parametrize("neighborhood", list(Neighborhood))
@pytest.mark.parametrize("periodic", [False, True])
def test_empty_active_region_has_no_frontier(neighborhood, periodic):
    mask = np.zeros((7, 9), dtype=bool)
    frontier = active_frontier(mask, neighborhood, periodic)
    assert frontier.dtype == np.bool_
    assert frontier.shape == mask.shape
    assert not frontier.any()


@pytest.mark.parametrize("neighborhood", list(Neighborhood))
def test_isolated_active_cell_is_its_own_frontier(neighborhood):
    mask = np.zeros((7, 9), dtype=bool)
    mask[3, 4] = True
    result = active_frontier(mask, neighborhood)
    np.testing.assert_array_equal(result, mask)


@pytest.mark.parametrize("neighborhood", list(Neighborhood))
def test_full_torus_has_no_frontier(neighborhood):
    mask = np.ones((7, 9), dtype=bool)
    assert not active_frontier(
        mask, neighborhood, periodic_boundary=True
    ).any()


@pytest.mark.parametrize("neighborhood", list(Neighborhood))
def test_full_open_rectangle_has_only_external_border(neighborhood):
    mask = np.ones((7, 9), dtype=bool)
    frontier = active_frontier(
        mask, neighborhood, periodic_boundary=False
    )
    expected = np.ones_like(mask)
    expected[1:-1, 1:-1] = False
    np.testing.assert_array_equal(frontier, expected)
    assert int(frontier.sum()) == 2 * (7 + 9) - 4


@pytest.mark.parametrize("neighborhood", list(Neighborhood))
def test_three_by_three_active_block_excludes_its_center(neighborhood):
    mask = np.zeros((9, 9), dtype=bool)
    mask[3:6, 3:6] = True
    frontier = active_frontier(mask, neighborhood)
    assert frontier.sum() == 8
    assert not frontier[4, 4]
    assert frontier[3, 3]
    assert not frontier[2, 2]


def test_moore_and_von_neumann_define_different_frontiers():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    mask[3, 4] = True
    mask[5, 4] = True
    mask[4, 3] = True
    mask[4, 5] = True

    moore = active_frontier(mask, Neighborhood.MOORE)
    neumann = active_frontier(mask, Neighborhood.VON_NEUMANN)

    assert moore[4, 4]
    assert not neumann[4, 4]


def test_toroidal_frontier_detects_opposite_corner_neighbor():
    mask = np.ones((7, 7), dtype=bool)
    mask[0, 0] = False

    moore = active_frontier(mask, Neighborhood.MOORE, True)
    neumann = active_frontier(mask, Neighborhood.VON_NEUMANN, True)

    assert moore[6, 6]
    assert not neumann[6, 6]
    assert not moore[0, 0]
    assert not neumann[0, 0]


def test_frontier_does_not_mutate_source_mask():
    mask = np.zeros((9, 9), dtype=bool)
    mask[3:6, 3:6] = True
    before = mask.copy()

    active_frontier(mask)

    np.testing.assert_array_equal(mask, before)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.zeros(9, dtype=bool),
        np.zeros((3, 3, 3), dtype=bool),
        np.zeros((9, 9), dtype=np.int8),
        np.zeros((9, 9), dtype=float),
    ],
)
def test_frontier_rejects_non_boolean_or_non_2d_mask(bad_mask):
    with pytest.raises(ValueError):
        active_frontier(bad_mask)


def test_frontier_rejects_unknown_neighborhood():
    with pytest.raises(ValueError):
        active_frontier(np.ones((9, 9), dtype=bool), "unknown")


# ============================================================
# 2. EXTRACAO DE PADROES ESPACIAIS DOS ESTADOS SEIR
# ============================================================

def test_spatial_masks_classify_all_four_seir_states():
    states = seir_grid()
    states[1, 1] = HealthState.EXPOSED
    states[3, 3] = HealthState.INFECTIOUS
    states[6, 6] = HealthState.RECOVERED

    infected = spatial_mask(states, "infectious")
    active = spatial_mask(states, "active")
    cumulative = spatial_mask(states, "ever_infected")
    frontier = spatial_mask(states, "frontier")

    assert int(infected.sum()) == 1
    assert infected[3, 3]
    assert int(active.sum()) == 2
    assert active[1, 1] and active[3, 3]
    assert int(cumulative.sum()) == 3
    assert cumulative[6, 6]

    np.testing.assert_array_equal(frontier, active)

    assert all(
        x.dtype == np.bool_
        for x in (infected, active, cumulative, frontier)
    )


def test_recovered_only_has_cumulative_but_no_active_frontier():
    states = seir_grid()
    states[4, 4] = HealthState.RECOVERED

    assert spatial_mask(states, "ever_infected").sum() == 1
    assert not spatial_mask(states, "active").any()
    assert not spatial_mask(states, "frontier").any()
    assert not spatial_mask(states, "infectious").any()


def test_spatial_frontier_uses_configured_boundary():
    states = np.full(
        (7, 7),
        HealthState.EXPOSED,
        dtype=np.int8,
    )

    torus = spatial_mask(
        states,
        "frontier",
        periodic_boundary=True,
    )

    open_boundary = spatial_mask(
        states,
        "frontier",
        periodic_boundary=False,
    )

    assert not torus.any()
    assert open_boundary.sum() == 24
    assert not open_boundary[3, 3]


def test_spatial_mask_does_not_modify_states():
    states = seir_grid()
    states[4, 4] = HealthState.INFECTIOUS
    original = states.copy()

    for kind in (
        "infectious",
        "active",
        "ever_infected",
        "frontier",
    ):
        spatial_mask(states, kind)

    np.testing.assert_array_equal(states, original)


@pytest.mark.parametrize(
    "bad_states",
    [
        np.zeros(8, dtype=np.int8),
        np.zeros((4, 4, 4), dtype=np.int8),
        np.zeros((4, 4), dtype=float),
        np.zeros((4, 4), dtype=bool),
        np.full((4, 4), -1, dtype=np.int8),
        np.full((4, 4), 4, dtype=np.int8),
    ],
)
def test_spatial_mask_rejects_invalid_seir_matrix(bad_states):
    with pytest.raises(ValueError):
        spatial_mask(bad_states)


def test_spatial_mask_rejects_unknown_kind():
    with pytest.raises(ValueError):
        spatial_mask(seir_grid(), kind="unknown")


# ============================================================
# 3. CONTAGEM DE CAIXAS OCUPADAS
# ============================================================

@pytest.mark.parametrize("size", [1, 2, 4, 9])
def test_empty_mask_occupies_no_boxes(size):
    assert count_occupied_boxes(
        np.zeros((9, 9), dtype=bool),
        size,
    ) == 0


@pytest.mark.parametrize("size", [1, 2, 3, 9])
def test_single_pixel_occupies_exactly_one_box(size):
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True

    assert count_occupied_boxes(mask, size) == 1


@pytest.mark.parametrize(
    "size,expected",
    [
        (1, 80),
        (2, 40),
        (4, 20),
        (5, 16),
        (8, 10),
        (10, 8),
        (16, 5),
        (20, 4),
    ],
)
def test_horizontal_line_occupies_known_number_of_boxes(size, expected):
    mask = np.zeros((80, 80), dtype=bool)
    mask[40, :] = True

    assert count_occupied_boxes(mask, size) == expected


@pytest.mark.parametrize(
    "size,expected",
    [
        (1, 4096),
        (2, 1024),
        (4, 256),
        (8, 64),
        (16, 16),
        (64, 1),
    ],
)
def test_filled_square_occupies_known_number_of_boxes(size, expected):
    mask = np.ones((64, 64), dtype=bool)

    assert count_occupied_boxes(mask, size) == expected


def test_non_divisible_rectangle_is_padded_only_at_trailing_edges():
    mask = np.zeros((7, 9), dtype=bool)

    mask[0, 0] = True
    mask[3, 3] = True
    mask[4, 4] = True
    mask[6, 8] = True

    assert count_occupied_boxes(mask, 4) == 3


def test_box_counting_uses_fixed_origin_not_translation_average():
    first = np.zeros((8, 8), dtype=bool)
    first[3, 3] = True
    first[3, 4] = True

    moved = np.zeros((8, 8), dtype=bool)
    moved[2, 2] = True
    moved[2, 3] = True

    assert count_occupied_boxes(first, 4) == 2
    assert count_occupied_boxes(moved, 4) == 1


def test_box_counting_preserves_input_array():
    mask = np.zeros((7, 9), dtype=bool)
    mask[0, 8] = True
    original = mask.copy()

    count_occupied_boxes(mask, 4)

    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.zeros(5, dtype=bool),
        np.zeros((3, 3), dtype=int),
        np.zeros((3, 3), dtype=float),
        np.zeros((0, 4), dtype=bool),
    ],
)
def test_box_count_rejects_invalid_mask(bad_mask):
    with pytest.raises(ValueError):
        count_occupied_boxes(bad_mask, 2)


@pytest.mark.parametrize(
    "bad_size",
    [-1, 0, 1.5, True, None, "2"],
)
def test_box_count_rejects_invalid_box_size(bad_size):
    with pytest.raises(ValueError):
        count_occupied_boxes(
            np.ones((8, 8), dtype=bool),
            bad_size,
        )


# ============================================================
# 4. ESTIMATIVA DE DIMENSAO EM ESCALA FINITA
# ============================================================

def test_full_square_has_dimension_approximately_two():
    mask = np.ones((80, 80), dtype=bool)

    result = estimate_box_dimension(mask, SCALES)

    assert isinstance(result, BoxCountingResult)
    assert result.status == "ok"

    assert result.dimension == pytest.approx(
        2.0,
        abs=1e-10,
    )

    assert result.r_squared == pytest.approx(
        1.0,
        abs=1e-10,
    )

    assert result.box_sizes == SCALES

    assert result.box_counts == (
        1600,
        400,
        256,
        100,
        64,
        25,
        16,
    )

    assert result.scales_used == len(SCALES)
    assert result.occupied_cells == 6400


@pytest.mark.parametrize("axis", [0, 1])
def test_straight_line_has_dimension_approximately_one(axis):
    mask = np.zeros((80, 80), dtype=bool)

    if axis == 0:
        mask[40, :] = True
    else:
        mask[:, 40] = True

    result = estimate_box_dimension(mask, SCALES)

    assert result.status == "ok"

    assert result.dimension == pytest.approx(
        1.0,
        abs=1e-10,
    )

    assert result.r_squared == pytest.approx(
        1.0,
        abs=1e-10,
    )


def test_finite_subsquare_has_dimension_near_two_not_exact():
    mask = np.zeros((80, 80), dtype=bool)
    mask[20:60, 20:60] = True

    result = estimate_box_dimension(mask, SCALES)

    assert result.status == "ok"
    assert 1.8 < result.dimension <= 2.0
    assert 0.95 <= result.r_squared <= 1.0
    assert result.occupied_cells == 1600


def test_empty_set_has_undefined_dimension():
    mask = np.zeros((80, 80), dtype=bool)

    result = estimate_box_dimension(mask, SCALES)

    assert result.status == "empty"
    assert result.occupied_cells == 0
    assert result.scales_used == len(SCALES)

    assert result.box_counts == (
        0,
    ) * len(SCALES)

    assert np.isnan(result.dimension)
    assert np.isnan(result.r_squared)


def test_one_pixel_has_constant_box_count_and_undefined_regression():
    mask = np.zeros((80, 80), dtype=bool)
    mask[30, 30] = True

    result = estimate_box_dimension(mask, SCALES)

    assert result.status == "constant_box_count"

    assert result.box_counts == (
        1,
    ) * len(SCALES)

    assert np.isnan(result.dimension)
    assert np.isnan(result.r_squared)


def test_insufficient_scales_are_recorded_without_fitting():
    result = estimate_box_dimension(
        np.ones((24, 24), dtype=bool),
        box_sizes=(2, 4, 8),
        min_valid_scales=4,
    )

    assert result.status == "insufficient_scales"
    assert result.scales_used == 3
    assert result.box_sizes == (2, 4, 8)
    assert np.isnan(result.dimension)


def test_scales_larger_than_grid_are_omitted():
    result = estimate_box_dimension(
        np.ones((24, 24), dtype=bool),
        box_sizes=(1, 2, 3, 4, 6, 12, 25, 30),
        min_valid_scales=4,
    )

    assert result.box_sizes == (
        1, 2, 3, 4, 6, 12
    )

    assert result.scales_used == 6
    assert 25 not in result.box_sizes

    assert result.dimension == pytest.approx(
        2.0,
        abs=1e-10,
    )


def test_weak_log_fit_is_flagged_not_misrepresented_as_valid():
    mask = np.zeros((80, 80), dtype=bool)
    mask[::7, ::11] = True

    result = estimate_box_dimension(mask, SCALES)

    assert result.status == "weak_fit"
    assert 0 <= result.r_squared < 0.95
    assert np.isfinite(result.dimension)


def test_dimension_slope_matches_independent_log_log_fit():
    mask = np.zeros((80, 80), dtype=bool)
    mask[20:60, 20:60] = True

    result = estimate_box_dimension(mask, SCALES)

    x = np.log(
        1 / np.array(result.box_sizes, dtype=float)
    )

    y = np.log(
        np.array(result.box_counts, dtype=float)
    )

    expected_slope = np.polyfit(
        x,
        y,
        1,
    )[0]

    assert result.dimension == pytest.approx(
        expected_slope
    )


def test_box_counting_result_is_immutable():
    result = estimate_box_dimension(
        np.ones((80, 80), dtype=bool)
    )

    with pytest.raises(FrozenInstanceError):
        result.dimension = 5.0


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.ones((6, 6), dtype=int),
        np.zeros(6, dtype=bool),
        np.ones((0, 6), dtype=bool),
    ],
)
def test_dimension_rejects_invalid_mask(bad_mask):
    with pytest.raises(ValueError):
        estimate_box_dimension(bad_mask)


@pytest.mark.parametrize(
    "bad_scales",
    [
        (),
        (2, 2, 4, 8),
        (8, 4, 2),
        (0, 2, 4),
        (-1, 2, 4),
        (True, 2, 4),
        (1.5, 2, 4),
    ],
)
def test_dimension_rejects_invalid_scales(bad_scales):
    with pytest.raises(ValueError):
        estimate_box_dimension(
            np.ones((24, 24), dtype=bool),
            box_sizes=bad_scales,
        )


@pytest.mark.parametrize(
    "bad_min",
    [0, 1, 2, True, 3.5],
)
def test_dimension_rejects_invalid_minimum_scale_count(bad_min):
    with pytest.raises(ValueError):
        estimate_box_dimension(
            np.ones((24, 24), dtype=bool),
            min_valid_scales=bad_min,
        )


# ============================================================
# 5. SNAPSHOTS ESPACIAIS E INTEGRACAO COM O SIMULADOR
# ============================================================

def test_snapshot_analysis_sorts_days_and_exports_auditable_counts():
    config = simulation_config()

    empty = seir_grid((24, 24))

    single = empty.copy()
    single[12, 12] = HealthState.INFECTIOUS

    cluster = empty.copy()
    cluster[11:14, 11:14] = HealthState.EXPOSED

    snapshots = {
        6: cluster,
        0: empty,
        3: single,
    }

    table = analyze_snapshots(
        snapshots,
        config,
        kind="frontier",
    )

    assert isinstance(table, pd.DataFrame)

    assert table["day"].tolist() == [
        0, 3, 6
    ]

    assert table["pattern"].tolist() == [
        "frontier"
    ] * 3

    assert table["occupied_cells"].tolist() == [
        0, 1, 8
    ]

    assert table["fit_status"].tolist() == [
        "empty",
        "constant_box_count",
        "weak_fit",
    ]

    assert np.isnan(
        table.loc[
            table.day == 0,
            "dimension_boxcount",
        ].iloc[0]
    )

    for size in SCALES:
        column = f"boxes_{size}"

        assert column in table.columns

        for day, states in snapshots.items():
            mask = spatial_mask(
                states,
                "frontier",
            )

            expected = count_occupied_boxes(
                mask,
                size,
            )

            actual = int(
                table.loc[
                    table.day == day,
                    column,
                ].iloc[0]
            )

            assert actual == expected

    assert (
        table["valid_scales"] == len(SCALES)
    ).all()


def test_snapshot_analysis_respects_kind_and_grid_topology():
    config = simulation_config()

    config = replace(
        config,
        grid=replace(
            config.grid,
            periodic_boundary=False,
        ),
    )

    states = np.full(
        (24, 24),
        HealthState.EXPOSED,
        dtype=np.int8,
    )

    snapshots = {
        0: states
    }

    active = analyze_snapshots(
        snapshots,
        config,
        kind="active",
    )

    frontier = analyze_snapshots(
        snapshots,
        config,
        kind="frontier",
    )

    infectious = analyze_snapshots(
        snapshots,
        config,
        kind="infectious",
    )

    assert int(
        active.iloc[0]["occupied_cells"]
    ) == 24 * 24

    assert int(
        frontier.iloc[0]["occupied_cells"]
    ) == 4 * 24 - 4

    assert int(
        infectious.iloc[0]["occupied_cells"]
    ) == 0

    assert infectious.iloc[0]["fit_status"] == "empty"


def test_real_simulation_snapshots_are_accepted_and_reproducible():
    config = simulation_config(
        days=6,
        seed=101,
    )

    run_a = run_simulation(
        config,
        snapshot_days=(0, 3, 6),
    )

    run_b = run_simulation(
        config,
        snapshot_days=(0, 3, 6),
    )

    spatial_a = analyze_snapshots(
        run_a.snapshots,
        config,
    )

    spatial_b = analyze_snapshots(
        run_b.snapshots,
        config,
    )

    pd.testing.assert_frame_equal(
        spatial_a,
        spatial_b,
    )

    assert spatial_a["day"].tolist() == [
        0, 3, 6
    ]

    for day in spatial_a["day"]:

        mask = spatial_mask(
            run_a.snapshots[day],
            "frontier",
        )

        observed = int(
            spatial_a.loc[
                spatial_a.day == day,
                "occupied_cells",
            ].iloc[0]
        )

        assert observed == int(mask.sum())


def test_snapshot_analysis_does_not_modify_saved_maps():
    config = simulation_config()

    states = seir_grid((24, 24))
    states[10:13, 10:13] = HealthState.INFECTIOUS

    original = states.copy()

    analyze_snapshots(
        {0: states},
        config,
    )

    np.testing.assert_array_equal(
        states,
        original,
    )


def test_snapshot_analysis_rejects_wrong_config():
    with pytest.raises(TypeError):
        analyze_snapshots(
            {
                0: seir_grid((24, 24))
            },
            {},
        )


@pytest.mark.parametrize(
    "bad_day",
    [-1, True, 1.5],
)
def test_snapshot_analysis_rejects_invalid_day(bad_day):
    with pytest.raises(ValueError):
        analyze_snapshots(
            {
                bad_day: seir_grid((24, 24))
            },
            simulation_config(),
        )


def test_snapshot_analysis_rejects_wrong_grid_shape():
    with pytest.raises(ValueError):
        analyze_snapshots(
            {
                0: seir_grid((23, 24))
            },
            simulation_config(),
        )


def test_snapshot_analysis_rejects_invalid_state_codes():
    bad = np.full(
        (24, 24),
        9,
        dtype=np.int8,
    )

    with pytest.raises(ValueError):
        analyze_snapshots(
            {
                0: bad
            },
            simulation_config(),
        )
