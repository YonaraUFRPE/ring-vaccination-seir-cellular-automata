
"""Testes do atraso de deteccao no automato celular SEIR.

Executar a partir da raiz do repositorio:
    python -m pytest tests/test_detection.py -v

Verificam apenas a logica computacional; nao sao resultados clinicos.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import (
    DetectionConfig,
    GridConfig,
    HealthState,
    SimulationConfig,
)
from src.detection import DetectionTracker
from src.models import step_seir


def make_grid(
    infectious=((3, 3),),
    exposed=(),
    recovered=(),
    shape=(7, 7),
):
    """Monta estados conhecidos para testar a observacao epidemiologica."""
    states = np.full(shape, HealthState.SUSCEPTIBLE, dtype=np.int8)

    for row, col in infectious:
        states[row, col] = HealthState.INFECTIOUS

    for row, col in exposed:
        states[row, col] = HealthState.EXPOSED

    for row, col in recovered:
        states[row, col] = HealthState.RECOVERED

    return states


def observe_days(
    tracker,
    states,
    delay,
    last_day,
    *,
    seed=42,
    probability=1.0,
):
    """Realiza observacoes sequenciais, incluindo o dia zero."""

    rng = np.random.default_rng(seed)

    config = DetectionConfig(
        delay_days=delay,
        detection_probability=probability,
    )

    return [
        tracker.observe(states, day, config, rng)
        for day in range(last_day + 1)
    ]


# ============================================================
# 1. INICIALIZACAO E DADOS REGISTRADOS
# ============================================================

def test_initial_infectious_onset_is_day_zero():
    """Casos inicialmente infecciosos entram em I no dia zero."""

    states = make_grid(
        infectious=((1, 1), (3, 3))
    )

    tracker = DetectionTracker(states)

    assert tracker.shape == (7, 7)

    assert tracker.onset_days[1, 1] == 0
    assert tracker.onset_days[3, 3] == 0
    assert tracker.onset_days[0, 0] == -1

    assert tracker.cumulative_detected == 0
    assert np.all(tracker.detected_days == -1)


def test_exposed_and_recovered_have_no_onset():
    """Expostos e recuperados nao possuem inicio infeccioso registrado."""

    states = make_grid(
        infectious=(),
        exposed=((2, 2),),
        recovered=((4, 4),),
    )

    tracker = DetectionTracker(states)

    assert np.all(tracker.onset_days == -1)


def test_internal_date_arrays_are_returned_as_copies():
    """Copias externas nao podem alterar o rastreador."""

    tracker = DetectionTracker(make_grid())

    copy_onset = tracker.onset_days
    copy_detected = tracker.detected_days

    copy_onset[3, 3] = 999
    copy_detected[3, 3] = 999

    assert tracker.onset_days[3, 3] == 0
    assert tracker.detected_days[3, 3] == -1


# ============================================================
# 2. ATRASOS DE DETECCAO: 0, 2, 5 E 8 DIAS
# ============================================================

@pytest.mark.parametrize(
    "delay",
    [0, 2, 5, 8],
)
def test_detection_occurs_exactly_after_configured_delay(delay):
    """A deteccao ocorre no primeiro dia elegivel."""

    states = make_grid()
    tracker = DetectionTracker(states)

    observations = observe_days(
        tracker,
        states,
        delay,
        delay + 1,
    )

    detections = [
        result.new_detections
        for result in observations
    ]

    assert detections == [0] * delay + [1, 0]

    assert tracker.detected_days[3, 3] == delay
    assert tracker.cumulative_detected == 1


def test_detected_case_is_not_counted_twice():
    """Cada individuo pode ser detectado somente uma vez."""

    states = make_grid()
    tracker = DetectionTracker(states)

    observations = observe_days(
        tracker,
        states,
        0,
        4,
    )

    assert [
        result.new_detections
        for result in observations
    ] == [1, 0, 0, 0, 0]

    assert [
        result.active_detections
        for result in observations
    ] == [1, 1, 1, 1, 1]

    assert tracker.cumulative_detected == 1


def test_only_infectious_individuals_can_be_detected():
    """Somente individuos no estado I podem ser diagnosticados."""

    states = make_grid(
        infectious=((3, 3),),
        exposed=((2, 2),),
        recovered=((4, 4),),
    )

    tracker = DetectionTracker(states)

    observation = tracker.observe(
        states,
        0,
        DetectionConfig(delay_days=0),
        np.random.default_rng(5),
    )

    assert observation.new_detections == 1

    assert observation.active_detected_mask[3, 3]

    assert not observation.active_detected_mask[2, 2]
    assert not observation.active_detected_mask[4, 4]

    assert tracker.detected_days[2, 2] == -1
    assert tracker.detected_days[4, 4] == -1


def test_recovery_before_delay_prevents_retrospective_detection():
    """Quem se recupera antes do atraso nao e detectado depois."""

    states = make_grid()
    tracker = DetectionTracker(states)

    rng = np.random.default_rng(3)
    config = DetectionConfig(delay_days=2)

    first = tracker.observe(
        states,
        0,
        config,
        rng,
    )

    assert first.new_detections == 0

    states[3, 3] = HealthState.RECOVERED

    for day in (1, 2, 3, 4):

        observation = tracker.observe(
            states,
            day,
            config,
            rng,
        )

        assert observation.new_detections == 0
        assert observation.active_detections == 0

    assert tracker.cumulative_detected == 0


def test_recovery_after_detection_removes_active_but_keeps_history():
    """O diagnostico permanece registrado apos a recuperacao."""

    states = make_grid()
    tracker = DetectionTracker(states)

    rng = np.random.default_rng(4)
    config = DetectionConfig(delay_days=0)

    day_zero = tracker.observe(
        states,
        0,
        config,
        rng,
    )

    assert day_zero.new_detections == 1

    states[3, 3] = HealthState.RECOVERED

    day_one = tracker.observe(
        states,
        1,
        config,
        rng,
    )

    assert day_one.new_detections == 0
    assert day_one.active_detections == 0
    assert day_one.cumulative_detected == 1

    assert tracker.detected_days[3, 3] == 0


# ============================================================
# 3. PROBABILIDADE DE DETECCAO
# ============================================================

def test_detection_probability_zero_never_detects():
    """Com probabilidade zero, nenhum caso e identificado."""

    states = make_grid(
        infectious=((1, 1), (3, 3), (5, 5))
    )

    tracker = DetectionTracker(states)

    results = observe_days(
        tracker,
        states,
        delay=0,
        last_day=9,
        probability=0.0,
    )

    assert all(
        result.new_detections == 0
        for result in results
    )

    assert tracker.cumulative_detected == 0


def test_detection_probability_one_detects_all_eligible():
    """Com probabilidade um, todos os elegiveis sao detectados."""

    states = make_grid(
        infectious=((1, 1), (3, 3), (5, 5))
    )

    tracker = DetectionTracker(states)

    result = tracker.observe(
        states,
        0,
        DetectionConfig(0, 1.0),
        np.random.default_rng(22),
    )

    assert result.new_detections == 3
    assert result.active_detections == 3
    assert result.cumulative_detected == 3


def test_failed_detection_is_retried_on_later_day():
    """Casos nao detectados continuam elegiveis nos dias seguintes."""

    states = make_grid()
    tracker = DetectionTracker(states)

    rng = np.random.default_rng(11)

    first = tracker.observe(
        states,
        0,
        DetectionConfig(0, 0.0),
        rng,
    )

    second = tracker.observe(
        states,
        1,
        DetectionConfig(0, 1.0),
        rng,
    )

    assert first.new_detections == 0
    assert second.new_detections == 1

    assert tracker.detected_days[3, 3] == 1


def test_seeded_partial_detection_matches_rng_draws():
    """Confere os sorteios de uma deteccao probabilistica."""

    locations = tuple(
        (row, col)
        for row in range(7)
        for col in range(7)
    )

    states = make_grid(
        infectious=locations
    )

    tracker = DetectionTracker(states)

    seed = 101

    expected = (
        np.random.default_rng(seed).random(states.shape)
        < 0.4
    )

    observed = tracker.observe(
        states,
        0,
        DetectionConfig(0, 0.4),
        np.random.default_rng(seed),
    )

    np.testing.assert_array_equal(
        observed.newly_detected_mask,
        expected,
    )

    assert observed.new_detections == int(
        expected.sum()
    )


def test_same_seed_produces_same_detection_history():
    """Sementes iguais devem gerar os mesmos diagnosticos."""

    locations = tuple(
        (row, col)
        for row in range(7)
        for col in range(7)
    )

    states = make_grid(
        infectious=locations
    )

    first = observe_days(
        DetectionTracker(states),
        states,
        1,
        4,
        seed=123,
        probability=0.35,
    )

    second = observe_days(
        DetectionTracker(states),
        states,
        1,
        4,
        seed=123,
        probability=0.35,
    )

    for result_a, result_b in zip(first, second):

        np.testing.assert_array_equal(
            result_a.newly_detected_mask,
            result_b.newly_detected_mask,
        )

        np.testing.assert_array_equal(
            result_a.active_detected_mask,
            result_b.active_detected_mask,
        )

        assert (
            result_a.cumulative_detected
            == result_b.cumulative_detected
        )


def test_no_eligible_cases_still_consumes_full_grid_random_draws():
    """O gerador deve consumir sorteios mesmo sem casos elegiveis."""

    states = make_grid(infectious=())

    rng = np.random.default_rng(15)
    reference_rng = np.random.default_rng(15)

    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        rng,
    )

    reference_rng.random(states.shape)

    assert rng.random() == reference_rng.random()


# ============================================================
# 4. REGISTRO DE NOVOS INFECCIOSOS
# ============================================================

def test_new_infectious_case_can_be_detected_on_onset_day():
    """Um novo I pode ser detectado imediatamente se o atraso for zero."""

    states = make_grid(
        infectious=(),
        exposed=((2, 2),),
    )

    tracker = DetectionTracker(states)

    rng = np.random.default_rng(5)
    config = DetectionConfig(delay_days=0)

    tracker.observe(states, 0, config, rng)

    new_infectious = np.zeros(
        states.shape,
        dtype=bool,
    )

    new_infectious[2, 2] = True

    tracker.register_new_infectious(
        new_infectious,
        onset_day=1,
    )

    states[2, 2] = HealthState.INFECTIOUS

    result = tracker.observe(
        states,
        1,
        config,
        rng,
    )

    assert result.new_detections == 1

    assert tracker.onset_days[2, 2] == 1
    assert tracker.detected_days[2, 2] == 1


def test_delay_is_measured_from_entering_I_not_entering_E():
    """O atraso comeca na entrada em I e nao na exposicao."""

    states = make_grid(
        infectious=(),
        exposed=((2, 2),),
    )

    tracker = DetectionTracker(states)

    rng = np.random.default_rng(6)
    config = DetectionConfig(delay_days=2)

    tracker.observe(states, 0, config, rng)

    event = np.zeros(
        states.shape,
        dtype=bool,
    )

    event[2, 2] = True

    tracker.register_new_infectious(
        event,
        onset_day=1,
    )

    states[2, 2] = HealthState.INFECTIOUS

    observations = [
        tracker.observe(states, day, config, rng)
        for day in (1, 2, 3)
    ]

    assert [
        result.new_detections
        for result in observations
    ] == [0, 0, 1]

    assert tracker.detected_days[2, 2] == 3


def test_two_cases_with_distinct_onsets_have_distinct_detection_days():
    """Casos com inicio diferente devem ter deteccoes diferentes."""

    states = make_grid(
        infectious=((1, 1),),
        exposed=((2, 2),),
    )

    tracker = DetectionTracker(states)

    rng = np.random.default_rng(7)
    config = DetectionConfig(delay_days=2)

    tracker.observe(states, 0, config, rng)

    new_infectious = np.zeros(
        states.shape,
        dtype=bool,
    )

    new_infectious[2, 2] = True

    tracker.register_new_infectious(
        new_infectious,
        onset_day=1,
    )

    states[2, 2] = HealthState.INFECTIOUS

    for day in (1, 2, 3):
        tracker.observe(
            states,
            day,
            config,
            rng,
        )

    assert tracker.detected_days[1, 1] == 2
    assert tracker.detected_days[2, 2] == 3
    assert tracker.cumulative_detected == 2


def test_infectious_without_onset_registration_is_rejected():
    """Novos infecciosos precisam ter sua data de inicio registrada."""

    states = make_grid(
        infectious=(),
        exposed=((2, 2),),
    )

    tracker = DetectionTracker(states)

    rng = np.random.default_rng(1)
    config = DetectionConfig(0)

    tracker.observe(states, 0, config, rng)

    states[2, 2] = HealthState.INFECTIOUS

    with pytest.raises(
        ValueError,
        match="sem inicio registrado",
    ):
        tracker.observe(
            states,
            1,
            config,
            rng,
        )


def test_registration_of_same_onset_twice_is_rejected():
    """O mesmo individuo nao pode entrar em I duas vezes."""

    states = make_grid(
        infectious=(),
        exposed=((2, 2),),
    )

    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(3),
    )

    mask = np.zeros(
        states.shape,
        dtype=bool,
    )

    mask[2, 2] = True

    tracker.register_new_infectious(
        mask,
        onset_day=1,
    )

    with pytest.raises(
        ValueError,
        match="novamente",
    ):
        tracker.register_new_infectious(
            mask,
            onset_day=1,
        )


def test_initial_infectious_cannot_be_registered_again():
    """Casos inicialmente infecciosos nao podem ser registrados outra vez."""

    states = make_grid()
    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(2),
    )

    mask = np.zeros(
        states.shape,
        dtype=bool,
    )

    mask[3, 3] = True

    with pytest.raises(
        ValueError,
        match="novamente",
    ):
        tracker.register_new_infectious(
            mask,
            onset_day=1,
        )


def test_empty_registration_does_not_create_new_cases():
    """Uma mascara vazia nao deve criar novos infecciosos."""

    states = make_grid()
    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(2),
    )

    empty_mask = np.zeros(
        states.shape,
        dtype=bool,
    )

    tracker.register_new_infectious(
        empty_mask,
        onset_day=1,
    )

    assert tracker.onset_days[3, 3] == 0

    assert np.count_nonzero(
        tracker.onset_days >= 0
    ) == 1


# ============================================================
# 5. INTEGRACAO COM A TRANSICAO E -> I DO SEIR
# ============================================================

def test_seir_step_onset_registration_and_observation_integrate():
    """Testa a integracao real entre models.py e detection.py."""

    base = SimulationConfig()

    config = replace(
        base,
        grid=GridConfig(
            rows=24,
            cols=24,
        ),
        disease=replace(
            base.disease,
            beta=0.0,
            sigma=1.0,
            gamma=0.0,
        ),
    )

    states = np.zeros(
        (24, 24),
        dtype=np.int8,
    )

    states[12, 12] = HealthState.EXPOSED

    tracker = DetectionTracker(states)
    rng = np.random.default_rng(12)

    day0 = tracker.observe(
        states,
        0,
        DetectionConfig(0),
        rng,
    )

    assert day0.new_detections == 0

    step = step_seir(
        states,
        config,
        np.random.default_rng(13),
    )

    assert step.new_infectious == 1

    tracker.register_new_infectious(
        step.new_infectious_mask,
        onset_day=1,
    )

    day1 = tracker.observe(
        step.states,
        1,
        DetectionConfig(0),
        rng,
    )

    assert day1.new_detections == 1
    assert tracker.detected_days[12, 12] == 1


# ============================================================
# 6. CONSISTENCIA DAS MASCARAS
# ============================================================

def test_observation_does_not_change_epidemiological_states():
    """Detectar nao modifica o estado biologico SEIR."""

    states = make_grid(
        infectious=((1, 1),),
        exposed=((2, 2),),
        recovered=((4, 4),),
    )

    before = states.copy()
    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(2),
    )

    np.testing.assert_array_equal(
        states,
        before,
    )


def test_result_masks_are_boolean_and_have_correct_shape():
    """As mascaras de deteccao devem ser booleanas e bidimensionais."""

    states = make_grid()
    tracker = DetectionTracker(states)

    observed = tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(2),
    )

    assert observed.day == 0

    assert (
        observed.newly_detected_mask.dtype
        == np.bool_
    )

    assert (
        observed.active_detected_mask.dtype
        == np.bool_
    )

    assert (
        observed.newly_detected_mask.shape
        == states.shape
    )

    assert (
        observed.active_detected_mask.shape
        == states.shape
    )


def test_modifying_returned_mask_does_not_corrupt_tracker():
    """Alteracoes em resultados externos nao devem afetar o rastreador."""

    states = make_grid()
    tracker = DetectionTracker(states)

    result = tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(2),
    )

    result.newly_detected_mask[:] = False
    result.active_detected_mask[:] = False

    assert tracker.cumulative_detected == 1
    assert tracker.detected_days[3, 3] == 0


# ============================================================
# 7. VALIDACAO DE ENTRADAS E ORDEM CRONOLOGICA
# ============================================================

@pytest.mark.parametrize(
    "invalid_states",
    [
        np.zeros((3, 3), dtype=float),
        np.zeros((3, 3), dtype=bool),
        np.zeros((3, 3, 3), dtype=np.int8),
        np.zeros(9, dtype=np.int8),
        np.array([[4]], dtype=np.int8),
        np.array([[-1]], dtype=np.int8),
    ],
)
def test_invalid_initial_states_rejected(invalid_states):
    """O rastreador rejeita grades iniciais invalidas."""

    with pytest.raises(ValueError):
        DetectionTracker(invalid_states)


@pytest.mark.parametrize(
    "bad_day",
    [-1, 1, 2, True, 0.5],
)
def test_first_observation_must_be_integer_day_zero(bad_day):
    """A primeira observacao deve ocorrer no dia zero."""

    tracker = DetectionTracker(make_grid())

    with pytest.raises(ValueError):
        tracker.observe(
            make_grid(),
            bad_day,
            DetectionConfig(0),
            np.random.default_rng(1),
        )


def test_repeated_observation_of_same_day_rejected():
    """Nao se pode observar o mesmo dia duas vezes."""

    states = make_grid()
    tracker = DetectionTracker(states)
    rng = np.random.default_rng(2)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        rng,
    )

    with pytest.raises(ValueError):
        tracker.observe(
            states,
            0,
            DetectionConfig(0),
            rng,
        )


def test_skipping_an_observation_day_rejected():
    """Nao se pode saltar dias na sequencia de observacao."""

    states = make_grid()
    tracker = DetectionTracker(states)
    rng = np.random.default_rng(2)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        rng,
    )

    with pytest.raises(ValueError):
        tracker.observe(
            states,
            2,
            DetectionConfig(0),
            rng,
        )


@pytest.mark.parametrize(
    "wrong_states",
    [
        np.zeros((6, 7), dtype=np.int8),
        np.zeros((7, 7), dtype=float),
        np.full((7, 7), 9, dtype=np.int8),
    ],
)
def test_invalid_observation_grid_rejected(wrong_states):
    """A grade observada precisa manter o formato e os estados validos."""

    tracker = DetectionTracker(make_grid())

    with pytest.raises(ValueError):
        tracker.observe(
            wrong_states,
            0,
            DetectionConfig(0),
            np.random.default_rng(1),
        )


def test_invalid_detection_config_rejected():
    """A configuracao deve ser DetectionConfig."""

    states = make_grid()

    with pytest.raises(TypeError):
        DetectionTracker(states).observe(
            states,
            0,
            {},
            np.random.default_rng(1),
        )


def test_invalid_rng_rejected():
    """A observacao exige um gerador NumPy valido."""

    states = make_grid()

    with pytest.raises(TypeError):
        DetectionTracker(states).observe(
            states,
            0,
            DetectionConfig(0),
            42,
        )


@pytest.mark.parametrize(
    "wrong_mask",
    [
        np.zeros((7, 7), dtype=np.int8),
        np.zeros((6, 7), dtype=bool),
        np.zeros(49, dtype=bool),
    ],
)
def test_invalid_registration_mask_rejected(wrong_mask):
    """O registro E -> I exige uma mascara booleana compativel."""

    states = make_grid()
    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(1),
    )

    with pytest.raises(ValueError):
        tracker.register_new_infectious(
            wrong_mask,
            onset_day=1,
        )


@pytest.mark.parametrize(
    "wrong_onset_day",
    [-1, 0, 2, True, 1.5],
)
def test_registration_requires_the_next_day(wrong_onset_day):
    """O inicio infeccioso deve ser registrado no dia seguinte."""

    states = make_grid()
    tracker = DetectionTracker(states)

    tracker.observe(
        states,
        0,
        DetectionConfig(0),
        np.random.default_rng(1),
    )

    empty_mask = np.zeros(
        states.shape,
        dtype=bool,
    )

    with pytest.raises(ValueError):
        tracker.register_new_infectious(
            empty_mask,
            onset_day=wrong_onset_day,
        )
