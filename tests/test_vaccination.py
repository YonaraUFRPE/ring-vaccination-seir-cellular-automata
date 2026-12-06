
"""Testes automatizados das estrategias de vacinacao do SEIR espacial.

Executar na raiz do repositorio:
    python -m pytest tests/test_vaccination.py -v

Verificam selecao espacial, limites de doses, informacao observavel,
ativacao da protecao e integracao com deteccao e transicoes SEIR.
Nao constituem dados de eficacia clinica.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import (
    DetectionConfig,
    GridConfig,
    HealthState,
    Neighborhood,
    SimulationConfig,
    SpatialAnalysisConfig,
    VaccinationStrategy,
)
from src.detection import DetectionTracker
from src.grid import ring_candidate_mask
from src.models import step_seir
from src.vaccination import VaccinationTracker


SHAPE = (12, 12)
CENTER = (6, 6)


def make_config(strategy=VaccinationStrategy.RING, **settings):
    """Configuracao pequena, com escalas compativeis para os testes."""
    base = SimulationConfig()
    vaccination = replace(
        base.vaccination,
        strategy=strategy,
        **settings,
    )
    return replace(
        base,
        grid=GridConfig(rows=12, cols=12),
        spatial=SpatialAnalysisConfig(
            box_sizes=(1, 2, 3, 4, 6, 12),
            min_valid_scales=4,
        ),
        vaccination=vaccination,
    )


def detection_masks(*active_positions, known_extra=()):
    """Retorna casos ativos e todos os casos conhecidos (inclusive antigos)."""
    active = np.zeros(SHAPE, dtype=bool)
    known = np.zeros(SHAPE, dtype=bool)
    for position in active_positions:
        active[position] = True
        known[position] = True
    for position in known_extra:
        known[position] = True
    return active, known


def vaccinate_day(tracker, day, active, known=None, seed=42):
    """Executa uma campanha diaria com semente controlada."""
    return tracker.vaccinate(
        day,
        active,
        np.random.default_rng(seed),
        known_detected_mask=known,
    )


# ============================================================
# 1. ESTRATEGIAS, INICIALIZACAO E GATILHO DE CAMPANHA
# ============================================================

def test_new_tracker_starts_without_doses_or_protection():
    tracker = VaccinationTracker(make_config())
    assert tracker.total_doses == 0
    assert np.all(tracker.vaccinated_days == -1)
    assert not tracker.protected_mask(0).any()


def test_no_vaccination_strategy_never_applies_doses():
    tracker = VaccinationTracker(make_config(VaccinationStrategy.NONE))
    active, known = detection_masks(CENTER)
    for day in range(3):
        result = vaccinate_day(tracker, day, active, known)
        assert not result.campaign_active
        assert result.doses_today == 0
        assert result.total_doses == 0
        assert not result.newly_vaccinated_mask.any()
    assert tracker.total_doses == 0


@pytest.mark.parametrize(
    "strategy", [VaccinationStrategy.RANDOM, VaccinationStrategy.RING]
)
def test_reactive_campaign_waits_for_first_detection(strategy):
    tracker = VaccinationTracker(make_config(strategy))
    empty, _ = detection_masks()
    before = vaccinate_day(tracker, 0, empty, empty)
    assert not before.campaign_active
    assert before.doses_today == 0
    active, known = detection_masks(CENTER)
    after = vaccinate_day(tracker, 1, active, known)
    assert after.campaign_active
    assert after.doses_today > 0


def test_start_day_restriction_holds_even_after_detection():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, start_day=3, doses_per_day=7)
    )
    active, known = detection_masks(CENTER)
    for day in (0, 1, 2):
        result = vaccinate_day(tracker, day, active, known)
        assert not result.campaign_active
        assert result.doses_today == 0
    result = vaccinate_day(tracker, 3, active, known)
    assert result.campaign_active
    assert result.doses_today == 7


def test_random_campaign_can_start_without_detection_when_configured():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            start_after_first_detection=False,
            doses_per_day=9,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.campaign_active
    assert result.doses_today == 9


def test_ring_without_active_case_has_no_targets():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            start_after_first_detection=False,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.campaign_active
    assert result.doses_today == 0


def test_ring_does_not_target_around_only_historical_recovered_cases():
    tracker = VaccinationTracker(make_config(VaccinationStrategy.RING))
    active, known = detection_masks(known_extra=(CENTER,))
    result = vaccinate_day(tracker, 0, active, known)
    assert result.campaign_active
    assert result.doses_today == 0


def test_campaign_remains_active_after_previous_detection():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=5)
    )
    active, known = detection_masks(CENTER)
    first = vaccinate_day(tracker, 0, active, known)
    second = vaccinate_day(tracker, 1, active, known)
    assert first.campaign_active
    assert second.campaign_active
    assert (first.doses_today, second.doses_today) == (5, 5)


# ============================================================
# 2. LIMITES DE DOSES E ELEGIBILIDADE
# ============================================================

def test_random_respects_daily_limit_and_excludes_detected():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=10)
    )
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 10
    assert result.total_doses == 10
    assert int(result.newly_vaccinated_mask.sum()) == 10
    assert not result.newly_vaccinated_mask[CENTER]
    assert not np.any(result.newly_vaccinated_mask & known)


def test_random_selection_matches_independent_seeded_choice():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=10)
    )
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known, seed=101)
    eligible = ~known
    choices = np.random.default_rng(101).choice(
        np.flatnonzero(eligible), size=10, replace=False
    )
    expected = np.zeros(SHAPE, dtype=bool)
    expected.flat[choices] = True
    np.testing.assert_array_equal(result.newly_vaccinated_mask, expected)


def test_same_individual_cannot_receive_two_doses():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=20)
    )
    active, known = detection_masks(CENTER)
    first = vaccinate_day(tracker, 0, active, known, seed=1)
    second = vaccinate_day(tracker, 1, active, known, seed=2)
    assert first.doses_today == 20
    assert second.doses_today == 20
    assert not np.any(
        first.newly_vaccinated_mask & second.newly_vaccinated_mask
    )
    assert int((tracker.vaccinated_days >= 0).sum()) == 40


def test_total_dose_budget_is_not_exceeded():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            doses_per_day=10,
            max_total_doses=15,
            start_after_first_detection=False,
        )
    )
    empty, _ = detection_masks()
    counts = [
        vaccinate_day(tracker, day, empty, empty, seed=day).doses_today
        for day in range(4)
    ]
    assert counts == [10, 5, 0, 0]
    assert tracker.total_doses == 15


@pytest.mark.parametrize(
    "doses_per_day,max_total_doses", [(0, 50), (10, 0), (0, 0)]
)
def test_zero_daily_or_total_budget_applies_no_doses(
    doses_per_day, max_total_doses
):
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            doses_per_day=doses_per_day,
            max_total_doses=max_total_doses,
            start_after_first_detection=False,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.campaign_active
    assert result.doses_today == 0
    assert tracker.total_doses == 0


def test_when_only_three_people_are_eligible_only_three_are_vaccinated():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=40)
    )
    active = np.zeros(SHAPE, dtype=bool)
    known = np.ones(SHAPE, dtype=bool)
    available = ((0, 0), (5, 5), (11, 11))
    for cell in available:
        known[cell] = False
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 3
    assert result.total_doses == 3
    assert all(result.newly_vaccinated_mask[cell] for cell in available)


def test_formerly_detected_person_is_excluded_from_random_campaign():
    tracker = VaccinationTracker(
        make_config(VaccinationStrategy.RANDOM, doses_per_day=143)
    )
    active, known = detection_masks(known_extra=((4, 4),))
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 143
    assert not result.newly_vaccinated_mask[4, 4]


# ============================================================
# 3. GEOMETRIA E SELECAO NOS ANEIS
# ============================================================

@pytest.mark.parametrize(
    "neighborhood,radius,expected",
    [
        (Neighborhood.MOORE, 1, 8),
        (Neighborhood.MOORE, 2, 24),
        (Neighborhood.VON_NEUMANN, 1, 4),
        (Neighborhood.VON_NEUMANN, 2, 12),
    ],
)
def test_ring_selects_correct_neighborhood_size(
    neighborhood, radius, expected
):
    config = make_config(
        VaccinationStrategy.RING,
        ring_radius=radius,
        doses_per_day=40,
    )
    config = replace(
        config,
        grid=replace(config.grid, neighborhood=neighborhood),
    )
    tracker = VaccinationTracker(config)
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == expected
    assert not result.newly_vaccinated_mask[CENTER]


def test_selected_ring_cells_are_all_within_observed_ring():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            ring_radius=2,
            doses_per_day=6,
        )
    )
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known)
    candidates = ring_candidate_mask(
        active,
        radius=2,
        neighborhood=Neighborhood.MOORE,
        periodic_boundary=True,
    )
    assert result.doses_today == 6
    assert np.all(result.newly_vaccinated_mask <= candidates)


@pytest.mark.parametrize(
    "periodic,expected", [(True, 8), (False, 3)]
)
def test_corner_ring_respects_boundary_setting(periodic, expected):
    config = make_config(
        VaccinationStrategy.RING,
        ring_radius=1,
    )
    config = replace(
        config,
        grid=replace(config.grid, periodic_boundary=periodic),
    )
    tracker = VaccinationTracker(config)
    active, known = detection_masks((0, 0))
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == expected
    assert not result.newly_vaccinated_mask[0, 0]
    if periodic:
        assert result.newly_vaccinated_mask[11, 11]
    else:
        assert not result.newly_vaccinated_mask[11, 11]


def test_overlapping_rings_do_not_double_count_doses():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            ring_radius=1,
        )
    )
    active, known = detection_masks((6, 6), (6, 7))
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 10
    assert result.total_doses == 10
    assert not np.any(result.newly_vaccinated_mask & known)


def test_known_case_inside_ring_is_not_vaccinated():
    tracker = VaccinationTracker(make_config(VaccinationStrategy.RING))
    active, known = detection_masks(CENTER, known_extra=((6, 7),))
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 23
    assert not result.newly_vaccinated_mask[6, 7]


def test_ring_without_fallback_can_leave_daily_doses_unused():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            ring_radius=1,
            doses_per_day=40,
            ring_fallback_random=False,
        )
    )
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known)
    assert result.doses_today == 8
    assert result.total_doses == 8


def test_ring_with_fallback_random_fills_unused_daily_capacity():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            ring_radius=1,
            doses_per_day=20,
            ring_fallback_random=True,
        )
    )
    active, known = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known)
    ring = ring_candidate_mask(active, 1)
    assert result.doses_today == 20
    assert int((result.newly_vaccinated_mask & ring).sum()) == 8
    assert int((result.newly_vaccinated_mask & ~ring).sum()) == 12
    assert not result.newly_vaccinated_mask[CENTER]


def test_ring_fallback_can_vaccinate_randomly_without_active_cases():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RING,
            ring_radius=1,
            doses_per_day=7,
            ring_fallback_random=True,
            start_after_first_detection=False,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.campaign_active
    assert result.doses_today == 7


def test_ring_and_random_share_daily_budget_when_candidates_suffice():
    active, known = detection_masks(CENTER)
    outcomes = {}
    for strategy in (VaccinationStrategy.RING, VaccinationStrategy.RANDOM):
        tracker = VaccinationTracker(
            make_config(strategy, doses_per_day=10, max_total_doses=10)
        )
        outcomes[strategy] = vaccinate_day(
            tracker, 0, active, known
        ).doses_today
    assert outcomes[VaccinationStrategy.RING] == 10
    assert outcomes[VaccinationStrategy.RANDOM] == 10


# ============================================================
# 4. INICIO E EFEITO DA PROTECAO VACINAL
# ============================================================

def test_protection_starts_only_after_configured_delay():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            start_after_first_detection=False,
            doses_per_day=12,
            protection_delay_days=7,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.doses_today == 12
    assert result.people_with_effect_active == 0
    assert not tracker.protected_mask(6).any()
    assert int(tracker.protected_mask(7).sum()) == 12
    assert int(tracker.protected_mask(8).sum()) == 12


def test_protection_delay_zero_is_effective_on_vaccination_day():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            start_after_first_detection=False,
            doses_per_day=10,
            protection_delay_days=0,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    assert result.people_with_effect_active == 10
    np.testing.assert_array_equal(
        result.protected_mask, result.newly_vaccinated_mask
    )


def test_protection_tracks_vaccination_days_separately():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            start_after_first_detection=False,
            doses_per_day=8,
            protection_delay_days=2,
        )
    )
    empty, _ = detection_masks()
    first = vaccinate_day(tracker, 0, empty, empty, seed=3)
    second = vaccinate_day(tracker, 1, empty, empty, seed=4)
    assert first.doses_today == second.doses_today == 8
    assert int(tracker.protected_mask(1).sum()) == 0
    assert int(tracker.protected_mask(2).sum()) == 8
    assert int(tracker.protected_mask(3).sum()) == 16


def test_vaccination_does_not_cure_hidden_exposed_or_infectious_cases():
    config = make_config(
        VaccinationStrategy.RANDOM,
        start_after_first_detection=False,
        doses_per_day=144,
        max_total_doses=144,
        protection_delay_days=0,
        efficacy=1.0,
    )
    config = replace(
        config,
        disease=replace(config.disease, beta=1.0, sigma=0.0, gamma=0.0),
    )
    tracker = VaccinationTracker(config)
    empty, _ = detection_masks()
    vaccination = vaccinate_day(tracker, 0, empty, empty)
    assert vaccination.doses_today == 144

    states = np.full(SHAPE, HealthState.SUSCEPTIBLE, dtype=np.int8)
    states[CENTER] = HealthState.INFECTIOUS
    states[2, 2] = HealthState.EXPOSED
    result = step_seir(
        states,
        config,
        np.random.default_rng(1),
        protected_mask=vaccination.protected_mask,
    )
    assert result.new_exposures == 0
    assert result.states[CENTER] == HealthState.INFECTIOUS
    assert result.states[2, 2] == HealthState.EXPOSED
    assert vaccination.newly_vaccinated_mask[CENTER]
    assert vaccination.newly_vaccinated_mask[2, 2]


def test_protection_delay_does_not_prevent_exposures_before_activation():
    config = make_config(
        VaccinationStrategy.RANDOM,
        start_after_first_detection=False,
        doses_per_day=144,
        max_total_doses=144,
        protection_delay_days=3,
        efficacy=1.0,
    )
    config = replace(
        config,
        disease=replace(config.disease, beta=1.0, sigma=0.0, gamma=0.0),
    )
    tracker = VaccinationTracker(config)
    empty, _ = detection_masks()
    vaccination = vaccinate_day(tracker, 0, empty, empty)
    states = np.zeros(SHAPE, dtype=np.int8)
    states[CENTER] = HealthState.INFECTIOUS
    result = step_seir(
        states,
        config,
        np.random.default_rng(7),
        protected_mask=vaccination.protected_mask,
    )
    assert result.new_exposures == 8
    assert not vaccination.protected_mask.any()
    assert tracker.protected_mask(3).all()


def test_zero_efficacy_protection_flag_does_not_reduce_infection_risk():
    config = make_config(
        VaccinationStrategy.RANDOM,
        start_after_first_detection=False,
        doses_per_day=144,
        max_total_doses=144,
        protection_delay_days=0,
        efficacy=0.0,
    )
    config = replace(
        config,
        disease=replace(config.disease, beta=1.0, sigma=0.0, gamma=0.0),
    )
    tracker = VaccinationTracker(config)
    empty, _ = detection_masks()
    vaccination = vaccinate_day(tracker, 0, empty, empty)
    states = np.zeros(SHAPE, dtype=np.int8)
    states[CENTER] = HealthState.INFECTIOUS
    result = step_seir(
        states, config, np.random.default_rng(7),
        protected_mask=vaccination.protected_mask,
    )
    assert vaccination.people_with_effect_active == 144
    assert result.new_exposures == 8


# ============================================================
# 5. REPRODUTIBILIDADE E COPIAS DEFENSIVAS
# ============================================================

def test_same_seed_selects_same_random_recipients():
    config = make_config(VaccinationStrategy.RANDOM, doses_per_day=18)
    active, known = detection_masks(CENTER)
    first = vaccinate_day(VaccinationTracker(config), 0, active, known, seed=99)
    second = vaccinate_day(VaccinationTracker(config), 0, active, known, seed=99)
    np.testing.assert_array_equal(
        first.newly_vaccinated_mask, second.newly_vaccinated_mask
    )


def test_different_seeds_change_random_recipients():
    config = make_config(VaccinationStrategy.RANDOM, doses_per_day=18)
    active, known = detection_masks(CENTER)
    first = vaccinate_day(VaccinationTracker(config), 0, active, known, seed=99)
    second = vaccinate_day(VaccinationTracker(config), 0, active, known, seed=100)
    assert not np.array_equal(
        first.newly_vaccinated_mask, second.newly_vaccinated_mask
    )


def test_result_and_property_masks_do_not_modify_tracker():
    tracker = VaccinationTracker(
        make_config(
            VaccinationStrategy.RANDOM,
            doses_per_day=8,
            protection_delay_days=0,
            start_after_first_detection=False,
        )
    )
    empty, _ = detection_masks()
    result = vaccinate_day(tracker, 0, empty, empty)
    saved = tracker.vaccinated_days
    saved[:] = -1
    result.newly_vaccinated_mask[:] = False
    result.protected_mask[:] = False
    other = tracker.protected_mask(0)
    other[:] = False
    assert tracker.total_doses == 8
    assert int((tracker.vaccinated_days >= 0).sum()) == 8
    assert int(tracker.protected_mask(0).sum()) == 8


def test_vaccination_does_not_change_detection_masks():
    tracker = VaccinationTracker(make_config())
    active, known = detection_masks(CENTER)
    active_before = active.copy()
    known_before = known.copy()
    vaccinate_day(tracker, 0, active, known)
    np.testing.assert_array_equal(active, active_before)
    np.testing.assert_array_equal(known, known_before)


# ============================================================
# 6. INTEGRACAO COM A DETECCAO
# ============================================================

def test_detection_delay_controls_start_of_ring_campaign():
    config = make_config(VaccinationStrategy.RING, ring_radius=1)
    states = np.zeros(SHAPE, dtype=np.int8)
    states[CENTER] = HealthState.INFECTIOUS
    detector = DetectionTracker(states)
    vaccinator = VaccinationTracker(config)
    rng_detection = np.random.default_rng(12)
    rng_vaccination = np.random.default_rng(13)
    doses = []

    for day in range(4):
        detection = detector.observe(
            states,
            day,
            DetectionConfig(delay_days=2),
            rng_detection,
        )
        vaccination = vaccinator.vaccinate(
            day,
            detection.active_detected_mask,
            rng_vaccination,
            known_detected_mask=(detector.detected_days >= 0),
        )
        doses.append(vaccination.doses_today)

    assert doses == [0, 0, 8, 0]
    assert vaccinator.total_doses == 8


def test_recovery_before_detection_prevents_ring_campaign():
    config = make_config(VaccinationStrategy.RING, ring_radius=1)
    states = np.zeros(SHAPE, dtype=np.int8)
    states[CENTER] = HealthState.INFECTIOUS
    detector = DetectionTracker(states)
    vaccinator = VaccinationTracker(config)
    rng_detection = np.random.default_rng(21)
    rng_vaccination = np.random.default_rng(22)

    for day in range(4):
        if day == 1:
            states[CENTER] = HealthState.RECOVERED
        detection = detector.observe(
            states, day, DetectionConfig(delay_days=2), rng_detection
        )
        vaccination = vaccinator.vaccinate(
            day,
            detection.active_detected_mask,
            rng_vaccination,
            known_detected_mask=(detector.detected_days >= 0),
        )
        assert vaccination.doses_today == 0
        assert not vaccination.campaign_active
    assert vaccinator.total_doses == 0


# ============================================================
# 7. ENTRADAS INVALIDAS E ORDEM CRONOLOGICA
# ============================================================

def test_tracker_requires_simulation_config():
    with pytest.raises(TypeError):
        VaccinationTracker({})


@pytest.mark.parametrize("bad_day", [-1, 1, 2, 0.5, True])
def test_first_day_must_be_integer_zero(bad_day):
    tracker = VaccinationTracker(make_config())
    active, known = detection_masks(CENTER)
    with pytest.raises(ValueError):
        vaccinate_day(tracker, bad_day, active, known)


def test_duplicate_day_is_rejected():
    tracker = VaccinationTracker(make_config())
    active, known = detection_masks(CENTER)
    vaccinate_day(tracker, 0, active, known)
    with pytest.raises(ValueError):
        vaccinate_day(tracker, 0, active, known)


def test_skipped_day_is_rejected():
    tracker = VaccinationTracker(make_config())
    active, known = detection_masks(CENTER)
    vaccinate_day(tracker, 0, active, known)
    with pytest.raises(ValueError):
        vaccinate_day(tracker, 2, active, known)


@pytest.mark.parametrize("bad_day", [-1, 0.5, True])
def test_protected_mask_rejects_invalid_days(bad_day):
    tracker = VaccinationTracker(make_config())
    with pytest.raises(ValueError):
        tracker.protected_mask(bad_day)


def test_vaccinate_requires_numpy_generator():
    tracker = VaccinationTracker(make_config())
    active, known = detection_masks(CENTER)
    with pytest.raises(TypeError):
        tracker.vaccinate(0, active, 42, known_detected_mask=known)


@pytest.mark.parametrize(
    "invalid_active",
    [
        np.zeros((12, 12), dtype=np.int8),
        np.zeros((11, 12), dtype=bool),
        np.zeros(144, dtype=bool),
    ],
)
def test_invalid_active_detection_mask_rejected(invalid_active):
    tracker = VaccinationTracker(make_config())
    with pytest.raises(ValueError):
        vaccinate_day(tracker, 0, invalid_active)


@pytest.mark.parametrize(
    "invalid_known",
    [
        np.zeros((12, 12), dtype=np.int8),
        np.zeros((11, 12), dtype=bool),
        np.zeros(144, dtype=bool),
    ],
)
def test_invalid_known_detection_mask_rejected(invalid_known):
    tracker = VaccinationTracker(make_config())
    active, _ = detection_masks(CENTER)
    with pytest.raises(ValueError):
        vaccinate_day(tracker, 0, active, invalid_known)


def test_active_detected_must_be_subset_of_known_detected():
    tracker = VaccinationTracker(make_config())
    active, _ = detection_masks(CENTER)
    known = np.zeros(SHAPE, dtype=bool)
    with pytest.raises(ValueError):
        vaccinate_day(tracker, 0, active, known)


def test_omitted_known_mask_defaults_to_active_detected():
    tracker = VaccinationTracker(make_config())
    active, _ = detection_masks(CENTER)
    result = vaccinate_day(tracker, 0, active, known=None)
    assert result.doses_today == 24
    assert not result.newly_vaccinated_mask[CENTER]
