
"""Testes de integracao do motor diario SEIR com deteccao e vacinacao.

Executar a partir da raiz do repositorio:
    python -m pytest tests/test_simulation.py -v

Sao testes computacionais. Nao validam clinicamente o modelo.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import (
    GridConfig,
    SimulationConfig,
    VaccinationStrategy,
)
from src.simulation import SimulationResult, run_simulation
from src.spatial import analyze_snapshots


COMPARTMENTS = ("S", "E", "I", "R")

EVENTS = (
    "new_exposures",
    "new_infectious",
    "new_recoveries",
    "new_detections",
    "doses_today",
)


def make_config(
    *,
    strategy=VaccinationStrategy.NONE,
    delay=2,
    days=12,
    seed=2026,
    **disease_parameters,
):
    """Cenario pequeno e reprodutivel; ainda nao e um experimento final."""

    base = SimulationConfig()

    defaults = dict(
        initial_infectious=3,
        initial_exposed=1,
        beta=0.14,
        sigma=0.45,
        gamma=0.20,
    )

    defaults.update(disease_parameters)

    disease = replace(base.disease, **defaults)

    return replace(
        base,
        grid=GridConfig(rows=24, cols=24),
        disease=disease,
        detection=replace(
            base.detection,
            delay_days=delay,
        ),
        vaccination=replace(
            base.vaccination,
            strategy=strategy,
            doses_per_day=10,
            max_total_doses=40,
            protection_delay_days=2,
            ring_radius=1,
        ),
        days=days,
        seed=seed,
    )


def with_vaccine(config, **changes):
    """Altera somente parametros da politica vacinal."""

    return replace(
        config,
        vaccination=replace(
            config.vaccination,
            **changes,
        ),
    )


# ============================================================
# 1. EXECUCAO E ESTRUTURA DOS RESULTADOS
# ============================================================

@pytest.mark.parametrize(
    "strategy",
    list(VaccinationStrategy),
)
def test_all_strategies_run_and_return_valid_result(strategy):

    config = make_config(
        strategy=strategy,
        days=5,
    )

    result = run_simulation(config)

    assert isinstance(result, SimulationResult)

    assert result.config == config

    assert result.final_states.shape == (24, 24)

    assert result.summary["strategy"] == strategy.value

    assert result.summary["simulation_days"] == 5

    assert len(result.history) == 6


def test_history_contains_initial_state_and_one_row_per_day():

    config = make_config(days=7)

    history = run_simulation(config).history

    assert history["day"].tolist() == list(range(8))

    assert history["event_day"].tolist() == (
        [-1] + list(range(7))
    )

    assert len(history) == config.days + 1

    assert history.iloc[0]["S"] == 572
    assert history.iloc[0]["E"] == 1
    assert history.iloc[0]["I"] == 3
    assert history.iloc[0]["R"] == 0

    for event in EVENTS:
        assert history.iloc[0][event] == 0


def test_history_contains_expected_columns():

    history = run_simulation(
        make_config(days=2)
    ).history

    expected = {
        "day",
        "event_day",
        *COMPARTMENTS,
        *EVENTS,
        "active_detections",
        "cumulative_detections",
        "cumulative_doses",
        "vaccine_effect_active",
        "cumulative_infections",
    }

    assert expected.issubset(history.columns)

    assert not history[
        list(expected)
    ].isna().any().any()


# ============================================================
# 2. CONSERVACAO DA POPULACAO E CONTABILIDADE SEIR
# ============================================================

@pytest.mark.parametrize(
    "strategy",
    list(VaccinationStrategy),
)
def test_population_is_conserved_every_day(strategy):

    config = make_config(
        strategy=strategy,
        days=20,
    )

    history = run_simulation(config).history

    assert (
        history[list(COMPARTMENTS)].sum(axis=1) == 576
    ).all()

    assert (
        history[list(COMPARTMENTS)] >= 0
    ).all().all()


def test_every_daily_compartment_change_matches_recorded_events():

    history = run_simulation(
        make_config(days=20)
    ).history

    previous = history.iloc[:-1].reset_index(drop=True)

    current = history.iloc[1:].reset_index(drop=True)

    assert np.array_equal(
        current["S"].to_numpy(),
        (
            previous["S"]
            - current["new_exposures"]
        ).to_numpy(),
    )

    assert np.array_equal(
        current["E"].to_numpy(),
        (
            previous["E"]
            + current["new_exposures"]
            - current["new_infectious"]
        ).to_numpy(),
    )

    assert np.array_equal(
        current["I"].to_numpy(),
        (
            previous["I"]
            + current["new_infectious"]
            - current["new_recoveries"]
        ).to_numpy(),
    )

    assert np.array_equal(
        current["R"].to_numpy(),
        (
            previous["R"]
            + current["new_recoveries"]
        ).to_numpy(),
    )


def test_cumulative_infections_equal_population_minus_susceptibles():

    result = run_simulation(
        make_config(days=18)
    )

    h = result.history

    assert (
        h["cumulative_infections"]
        == 576 - h["S"]
    ).all()

    assert h[
        "cumulative_infections"
    ].is_monotonic_increasing

    assert h.iloc[-1]["cumulative_infections"] == (
        result.summary["cumulative_infections"]
    )

    assert result.summary["new_infections"] == (
        result.summary["cumulative_infections"]
        - result.summary["initial_infections"]
    )


def test_daily_event_counts_match_cumulative_differences():

    result = run_simulation(
        make_config(
            strategy=VaccinationStrategy.RANDOM,
            delay=0,
            days=12,
        )
    )

    h = result.history

    for cumulative, daily in (
        ("cumulative_infections", "new_exposures"),
        ("cumulative_detections", "new_detections"),
        ("cumulative_doses", "doses_today"),
    ):

        increments = (
            h[cumulative].diff().iloc[1:].to_numpy()
        )

        np.testing.assert_array_equal(
            increments,
            h[daily].iloc[1:],
        )


def test_summary_matches_recorded_history():

    result = run_simulation(
        make_config(
            strategy=VaccinationStrategy.RANDOM,
            delay=0,
            days=18,
        )
    )

    h = result.history
    s = result.summary

    assert s["peak_infectious"] == int(
        h["I"].max()
    )

    assert s["peak_day"] == int(
        h.loc[h["I"].idxmax(), "day"]
    )

    assert s["total_detected"] == int(
        h.iloc[-1]["cumulative_detections"]
    )

    assert s["doses_administered"] == int(
        h.iloc[-1]["cumulative_doses"]
    )

    assert s["active_cases_at_end"] == int(
        h.iloc[-1]["E"] + h.iloc[-1]["I"]
    )

    assert s["attack_rate"] == pytest.approx(
        s["cumulative_infections"] / 576
    )

    assert 0 <= s["attack_rate"] <= 1

    assert s["initial_infections"] == 4
    assert s["population"] == 576


def test_no_negative_disease_events():

    h = run_simulation(
        make_config(days=18)
    ).history

    assert (
        h[list(EVENTS)] >= 0
    ).all().all()

    assert (
        h["active_detections"] <= h["I"]
    ).all()

    assert (
        h["cumulative_detections"]
        <= h["cumulative_infections"]
    ).all()


# ============================================================
# 3. CASOS-LIMITE EPIDEMIOLOGICOS
# ============================================================

def test_without_initial_cases_no_epidemic_starts():

    config = make_config(
        days=7,
        beta=1.0,
        sigma=1.0,
        gamma=0.0,
        initial_infectious=0,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert (
        result.history["S"] == 576
    ).all()

    assert (
        result.history[["E", "I", "R"]] == 0
    ).all().all()

    assert result.summary["cumulative_infections"] == 0

    assert result.summary["peak_infectious"] == 0

    assert result.summary["extinction_day"] == 0

    assert result.summary["first_detection_day"] is None


def test_zero_beta_prevents_secondary_infections():

    config = make_config(
        days=12,
        beta=0.0,
    )

    result = run_simulation(config)

    assert result.summary["new_infections"] == 0

    assert result.summary["cumulative_infections"] == 4

    assert (
        result.history["new_exposures"] == 0
    ).all()

    assert (
        result.history["S"] == 572
    ).all()


def test_beta_one_infects_all_eight_moore_neighbors_on_first_day():

    config = make_config(
        days=1,
        beta=1.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.history.iloc[1]["new_exposures"] == 8

    assert result.history.iloc[1]["E"] == 8

    assert result.history.iloc[1]["I"] == 1

    assert result.summary["cumulative_infections"] == 9


def test_new_exposed_do_not_advance_twice_in_one_day():

    config = make_config(
        days=1,
        beta=1.0,
        sigma=1.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.history.iloc[1]["new_exposures"] == 8

    assert result.history.iloc[1]["new_infectious"] == 0

    assert result.history.iloc[1]["E"] == 8


def test_gamma_one_and_beta_zero_make_epidemic_extinct_on_day_one():

    config = make_config(
        days=5,
        beta=0.0,
        gamma=1.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.summary["extinction_day"] == 1

    assert result.summary["peak_infectious"] == 1

    assert result.summary["active_cases_at_end"] == 0

    assert (
        result.history.loc[
            result.history.day >= 1,
            "I",
        ] == 0
    ).all()


def test_extinction_is_none_if_active_cases_persist_through_horizon():

    config = make_config(
        days=5,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.summary["extinction_day"] is None

    assert result.summary["active_cases_at_end"] == 1


# ============================================================
# 4. DETECCAO E ORDEM TEMPORAL DOS EVENTOS
# ============================================================

@pytest.mark.parametrize(
    "delay",
    [0, 2, 5, 8],
)
def test_first_detection_respects_initial_infectious_onset(delay):

    config = make_config(
        days=10,
        delay=delay,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.summary["first_detection_day"] == delay

    assert result.summary["total_detected"] == 1

    h = result.history

    assert int(
        h.loc[
            h["day"] == delay + 1,
            "new_detections",
        ].iloc[0]
    ) == 1

    assert int(
        h.loc[
            h["day"] <= delay,
            "new_detections",
        ].sum()
    ) == 0

    assert (
        result.detected_days >= 0
    ).sum() == 1


def test_newly_infectious_is_detected_next_day_not_before():

    config = make_config(
        days=4,
        delay=0,
        beta=0.0,
        sigma=1.0,
        gamma=0.0,
        initial_infectious=0,
        initial_exposed=1,
    )

    result = run_simulation(config)

    assert result.history.iloc[1]["new_infectious"] == 1

    assert result.history.iloc[1]["new_detections"] == 0

    assert result.history.iloc[2]["new_detections"] == 1

    assert result.summary["first_detection_day"] == 1


def test_delay_for_newly_infectious_is_counted_from_entering_I():

    config = make_config(
        days=6,
        delay=2,
        beta=0.0,
        sigma=1.0,
        gamma=0.0,
        initial_infectious=0,
        initial_exposed=1,
    )

    result = run_simulation(config)

    assert result.summary["first_detection_day"] == 3

    assert result.history.iloc[4]["new_detections"] == 1


def test_case_recovered_before_detection_is_never_detected():

    config = make_config(
        days=6,
        delay=2,
        beta=0.0,
        sigma=0.0,
        gamma=1.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.summary["total_detected"] == 0

    assert result.summary["first_detection_day"] is None

    assert (
        result.detected_days == -1
    ).all()


def test_zero_detection_probability_never_triggers_reactive_vaccination():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=0,
        days=6,
        beta=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    config = replace(
        config,
        detection=replace(
            config.detection,
            detection_probability=0.0,
        ),
    )

    result = run_simulation(config)

    assert result.summary["total_detected"] == 0

    assert result.summary["doses_administered"] == 0

    assert (
        result.history["doses_today"] == 0
    ).all()


# ============================================================
# 5. VACINACAO: ORCAMENTO, TEMPO E INFORMACOES OBSERVADAS
# ============================================================

def test_control_never_administers_vaccines():

    result = run_simulation(
        make_config(
            strategy=VaccinationStrategy.NONE,
        )
    )

    assert result.summary["doses_administered"] == 0

    assert result.summary["dose_utilization"] == 0.0

    assert (
        result.history["cumulative_doses"] == 0
    ).all()

    assert (
        result.vaccinated_days == -1
    ).all()


def test_random_campaign_starts_only_when_case_is_detected():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=3,
        days=6,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.summary["first_detection_day"] == 3

    assert result.history["doses_today"].tolist() == [
        0, 0, 0, 0, 10, 10, 10,
    ]

    assert result.summary["doses_administered"] == 30


def test_ring_campaign_uses_only_observed_active_cases():

    config = make_config(
        strategy=VaccinationStrategy.RING,
        delay=3,
        days=6,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    result = run_simulation(config)

    assert result.history["doses_today"].tolist() == [
        0, 0, 0, 0, 8, 0, 0,
    ]

    assert result.summary["doses_administered"] == 8


def test_daily_and_total_vaccination_budgets_are_respected():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=0,
        days=6,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    config = with_vaccine(
        config,
        doses_per_day=8,
        max_total_doses=18,
    )

    result = run_simulation(config)

    assert result.history["doses_today"].tolist() == [
        0, 8, 8, 2, 0, 0, 0,
    ]

    assert result.summary["doses_administered"] == 18

    assert result.summary["dose_utilization"] == pytest.approx(
        1.0
    )

    assert int(
        (result.vaccinated_days >= 0).sum()
    ) == 18

    assert (
        result.history["doses_today"] <= 8
    ).all()

    assert (
        result.history["cumulative_doses"] <= 18
    ).all()


def test_ring_and_random_can_receive_exactly_same_actual_dose_budget():

    base = make_config(
        delay=0,
        days=3,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    totals = []

    for strategy in (
        VaccinationStrategy.RANDOM,
        VaccinationStrategy.RING,
    ):

        config = with_vaccine(
            replace(
                base,
                vaccination=replace(
                    base.vaccination,
                    strategy=strategy,
                ),
            ),
            doses_per_day=8,
            max_total_doses=8,
        )

        totals.append(
            run_simulation(config).summary[
                "doses_administered"
            ]
        )

    assert totals == [8, 8]


def test_no_vaccination_when_start_day_is_beyond_simulation():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=0,
        days=5,
    )

    config = with_vaccine(
        config,
        start_day=50,
    )

    result = run_simulation(config)

    assert result.summary["doses_administered"] == 0


def test_protection_does_not_activate_before_configured_delay():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=0,
        days=5,
        beta=0.0,
        sigma=0.0,
        gamma=0.0,
        initial_infectious=1,
        initial_exposed=0,
    )

    config = with_vaccine(
        config,
        doses_per_day=6,
        max_total_doses=6,
        protection_delay_days=3,
    )

    h = run_simulation(config).history

    assert h["doses_today"].tolist() == [
        0, 6, 0, 0, 0, 0,
    ]

    assert h["vaccine_effect_active"].tolist() == [
        0, 0, 0, 6, 6, 6,
    ]


def test_zero_total_vaccine_budget_has_well_defined_utilization():

    config = make_config(
        strategy=VaccinationStrategy.RANDOM,
        delay=0,
    )

    config = with_vaccine(
        config,
        max_total_doses=0,
    )

    result = run_simulation(config)

    assert result.summary["doses_administered"] == 0

    assert result.summary["dose_utilization"] == 0.0


# ============================================================
# 6. REPRODUTIBILIDADE DAS SIMULACOES
# ============================================================

def test_same_seed_reproduces_entire_trajectory_and_maps():

    config = make_config(
        strategy=VaccinationStrategy.RING,
        days=12,
    )

    first = run_simulation(
        config,
        snapshot_days=(0, 4, 12),
    )

    second = run_simulation(
        config,
        snapshot_days=(0, 4, 12),
    )

    pd.testing.assert_frame_equal(
        first.history,
        second.history,
    )

    assert first.summary == second.summary

    np.testing.assert_array_equal(
        first.final_states,
        second.final_states,
    )

    np.testing.assert_array_equal(
        first.detected_days,
        second.detected_days,
    )

    np.testing.assert_array_equal(
        first.vaccinated_days,
        second.vaccinated_days,
    )

    for day in (0, 4, 12):
        np.testing.assert_array_equal(
            first.snapshots[day],
            second.snapshots[day],
        )


def test_same_seed_produces_same_initial_map_under_all_strategies():

    maps = []

    for strategy in VaccinationStrategy:

        result = run_simulation(
            make_config(
                strategy=strategy,
                days=3,
            ),
            snapshot_days=(0,),
        )

        maps.append(
            result.snapshots[0]
        )

    for map_ in maps[1:]:

        np.testing.assert_array_equal(
            maps[0],
            map_,
        )


def test_different_seeds_change_randomly_initialized_map():

    first = make_config(
        days=2,
        seed=101,
        initial_placement="random",
        initial_infectious=6,
        initial_exposed=3,
    )

    second = replace(
        first,
        seed=102,
    )

    a = run_simulation(
        first,
        snapshot_days=(0,),
    ).snapshots[0]

    b = run_simulation(
        second,
        snapshot_days=(0,),
    ).snapshots[0]

    assert not np.array_equal(a, b)


def test_zero_efficacy_has_identical_epidemic_under_all_strategies():

    columns = [
        *COMPARTMENTS,
        "new_exposures",
        "new_infectious",
        "new_recoveries",
        "cumulative_infections",
        "new_detections",
    ]

    records = []

    for strategy in VaccinationStrategy:

        config = make_config(
            strategy=strategy,
            delay=0,
            days=12,
        )

        config = with_vaccine(
            config,
            efficacy=0.0,
            protection_delay_days=0,
        )

        records.append(
            run_simulation(config)
        )

    for result in records[1:]:

        pd.testing.assert_frame_equal(
            records[0].history[columns],
            result.history[columns],
        )

        np.testing.assert_array_equal(
            records[0].final_states,
            result.final_states,
        )


def test_control_epidemic_is_unchanged_by_detection_delay():

    config0 = make_config(
        strategy=VaccinationStrategy.NONE,
        delay=0,
        days=15,
    )

    config8 = replace(
        config0,
        detection=replace(
            config0.detection,
            delay_days=8,
        ),
    )

    first = run_simulation(config0)

    second = run_simulation(config8)

    columns = [
        *COMPARTMENTS,
        "new_exposures",
        "new_infectious",
        "new_recoveries",
        "cumulative_infections",
    ]

    pd.testing.assert_frame_equal(
        first.history[columns],
        second.history[columns],
    )

    np.testing.assert_array_equal(
        first.final_states,
        second.final_states,
    )


# ============================================================
# 7. SNAPSHOTS ESPACIAIS E VALIDACAO DE ENTRADAS
# ============================================================

def test_requested_snapshots_match_initial_and_final_states():

    config = make_config(days=10)

    result = run_simulation(
        config,
        snapshot_days=(0, 3, 10),
    )

    assert set(result.snapshots) == {
        0, 3, 10,
    }

    np.testing.assert_array_equal(
        result.snapshots[10],
        result.final_states,
    )

    assert int(
        (result.snapshots[0] == 2).sum()
    ) == 3

    for image in result.snapshots.values():

        assert image.shape == (24, 24)

        assert np.issubdtype(
            image.dtype,
            np.integer,
        )


def test_snapshots_are_not_saved_when_not_requested():

    assert run_simulation(
        make_config(days=3)
    ).snapshots == {}


def test_duplicate_snapshot_days_are_deduplicated():

    result = run_simulation(
        make_config(days=4),
        snapshot_days=(0, 0, 4, 4),
    )

    assert set(result.snapshots) == {
        0, 4,
    }


def test_snapshot_arrays_are_independent_of_final_states():

    result = run_simulation(
        make_config(days=5),
        snapshot_days=(0, 5),
    )

    original_final = result.final_states.copy()

    result.snapshots[5][:] = -1

    np.testing.assert_array_equal(
        result.final_states,
        original_final,
    )

    assert np.all(
        result.snapshots[0] >= 0
    )


def test_snapshots_can_be_analyzed_spatially():

    config = make_config(days=6)

    result = run_simulation(
        config,
        snapshot_days=(0, 3, 6),
    )

    analysis = analyze_snapshots(
        result.snapshots,
        config,
        kind="frontier",
    )

    assert analysis["day"].tolist() == [
        0, 3, 6,
    ]

    assert "dimension_boxcount" in analysis.columns

    assert "fit_status" in analysis.columns

    assert (
        analysis["occupied_cells"] >= 0
    ).all()


@pytest.mark.parametrize(
    "invalid_day",
    [-1, 5, 1.5, True],
)
def test_invalid_snapshot_days_are_rejected(invalid_day):

    with pytest.raises(ValueError):

        run_simulation(
            make_config(days=4),
            snapshot_days=(invalid_day,),
        )


@pytest.mark.parametrize(
    "invalid_config",
    [42, {}, "SEIR", []],
)
def test_invalid_config_type_is_rejected(invalid_config):

    with pytest.raises(TypeError):
        run_simulation(invalid_config)
