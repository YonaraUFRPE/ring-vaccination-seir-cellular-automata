
"""Testes automatizados das configuracoes do simulador SEIR.

Executar a partir da raiz do repositorio:

    python -m pytest tests/test_config.py -v

Os testes nao executam epidemias nem produzem resultados cientificos.
"""

from dataclasses import FrozenInstanceError

import pytest

from src.config import (
    DetectionConfig,
    DiseaseConfig,
    ExperimentConfig,
    GridConfig,
    HealthState,
    Neighborhood,
    SimulationConfig,
    SpatialAnalysisConfig,
    VaccinationConfig,
    VaccinationStrategy,
    make_scenario,
)


# ============================================================
# 1. ESTADOS EPIDEMIOLOGICOS
# ============================================================

def test_health_states():
    """Verifica os quatro estados do modelo SEIR."""

    assert HealthState.SUSCEPTIBLE == 0
    assert HealthState.EXPOSED == 1
    assert HealthState.INFECTIOUS == 2
    assert HealthState.RECOVERED == 3

    assert len(HealthState) == 4


def test_vaccination_strategies():
    """Confere as estrategias consideradas no estudo."""

    assert VaccinationStrategy.NONE.value == "none"
    assert VaccinationStrategy.RANDOM.value == "random"
    assert VaccinationStrategy.RING.value == "ring"


# ============================================================
# 2. CONFIGURACAO ESPACIAL
# ============================================================

def test_default_grid():
    """Confere a grade principal do experimento."""

    grid = GridConfig()

    assert grid.rows == 80
    assert grid.cols == 80
    assert grid.population == 6400

    assert grid.neighborhood == Neighborhood.MOORE
    assert grid.periodic_boundary is True


@pytest.mark.parametrize(
    "rows, cols",
    [
        (0, 80),
        (2, 80),
        (80, 2),
        (-1, 80),
        (80, -1),
    ],
)
def test_invalid_grid_dimensions(rows, cols):
    """Grades muito pequenas ou negativas sao rejeitadas."""

    with pytest.raises(ValueError):
        GridConfig(rows=rows, cols=cols)


def test_invalid_neighborhood():
    """A vizinhanca precisa ser uma opcao valida."""

    with pytest.raises(TypeError):
        GridConfig(neighborhood="invalid")


def test_custom_grid():
    """A populacao deve corresponder ao produto das dimensoes."""

    grid = GridConfig(
        rows=30,
        cols=40,
        neighborhood=Neighborhood.VON_NEUMANN,
        periodic_boundary=False,
    )

    assert grid.population == 1200
    assert grid.neighborhood == Neighborhood.VON_NEUMANN
    assert grid.periodic_boundary is False


# ============================================================
# 3. PARAMETROS EPIDEMIOLOGICOS
# ============================================================

def test_default_disease_parameters():
    """Confere os parametros exploratorios do SEIR."""

    disease = DiseaseConfig()

    assert disease.beta == pytest.approx(0.12)
    assert disease.sigma == pytest.approx(1 / 3)
    assert disease.gamma == pytest.approx(1 / 7)

    assert disease.initial_infectious == 8
    assert disease.initial_exposed == 0

    assert disease.initial_placement == "central_cluster"


@pytest.mark.parametrize(
    "parameter",
    ["beta", "sigma", "gamma"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [-0.01, 1.01, float("nan")],
)
def test_invalid_disease_probabilities(
    parameter,
    invalid_value,
):
    """Probabilidades fora de [0, 1] nao sao permitidas."""

    with pytest.raises(ValueError):
        DiseaseConfig(
            **{parameter: invalid_value}
        )


def test_valid_probability_boundaries():
    """Probabilidades zero e um sao matematicamente validas."""

    disease = DiseaseConfig(
        beta=0.0,
        sigma=1.0,
        gamma=1.0,
    )

    assert disease.beta == 0.0
    assert disease.sigma == 1.0
    assert disease.gamma == 1.0


def test_negative_initial_population():
    """Casos iniciais nao podem ser negativos."""

    with pytest.raises(ValueError):
        DiseaseConfig(initial_infectious=-1)

    with pytest.raises(ValueError):
        DiseaseConfig(initial_exposed=-1)


def test_invalid_initial_placement():
    """O posicionamento inicial deve ser reconhecido."""

    with pytest.raises(ValueError):
        DiseaseConfig(
            initial_placement="unknown"
        )


# ============================================================
# 4. DETECCAO DE CASOS
# ============================================================

def test_default_detection():
    """Confere o atraso e a probabilidade de deteccao."""

    detection = DetectionConfig()

    assert detection.delay_days == 2
    assert detection.detection_probability == 1.0


@pytest.mark.parametrize(
    "delay",
    [0, 2, 5, 8],
)
def test_detection_delays(delay):
    """Todos os atrasos planejados devem ser aceitos."""

    detection = DetectionConfig(
        delay_days=delay
    )

    assert detection.delay_days == delay


def test_invalid_detection():
    """Valores negativos ou probabilidades invalidas falham."""

    with pytest.raises(ValueError):
        DetectionConfig(delay_days=-1)

    with pytest.raises(ValueError):
        DetectionConfig(
            detection_probability=-0.1
        )

    with pytest.raises(ValueError):
        DetectionConfig(
            detection_probability=1.1
        )


# ============================================================
# 5. CONFIGURACAO VACINAL
# ============================================================

def test_default_vaccination():
    """Confere as regras iniciais de campanha."""

    vaccination = VaccinationConfig()

    assert vaccination.strategy == VaccinationStrategy.NONE

    assert vaccination.doses_per_day == 40
    assert vaccination.max_total_doses == 640

    assert vaccination.efficacy == pytest.approx(0.85)

    assert vaccination.protection_delay_days == 7
    assert vaccination.ring_radius == 2

    assert vaccination.start_after_first_detection is True


def test_ring_vaccination():
    """A estrategia em anel aceita raios positivos."""

    vaccination = VaccinationConfig(
        strategy=VaccinationStrategy.RING,
        ring_radius=3,
    )

    assert vaccination.strategy == VaccinationStrategy.RING
    assert vaccination.ring_radius == 3


def test_ring_requires_positive_radius():
    """Um anel de raio zero e uma configuracao invalida."""

    with pytest.raises(ValueError):
        VaccinationConfig(
            strategy=VaccinationStrategy.RING,
            ring_radius=0,
        )


@pytest.mark.parametrize(
    "parameter",
    [
        "doses_per_day",
        "max_total_doses",
        "start_day",
        "protection_delay_days",
        "ring_radius",
    ],
)
def test_negative_vaccination_parameters(parameter):
    """Quantidades e intervalos nao podem ser negativos."""

    with pytest.raises(ValueError):
        VaccinationConfig(
            **{parameter: -1}
        )


@pytest.mark.parametrize(
    "invalid_efficacy",
    [-0.01, 1.01],
)
def test_invalid_vaccine_efficacy(invalid_efficacy):
    """A eficacia deve permanecer entre zero e um."""

    with pytest.raises(ValueError):
        VaccinationConfig(
            efficacy=invalid_efficacy
        )


def test_invalid_vaccination_strategy():
    """Nao podemos utilizar estrategias desconhecidas."""

    with pytest.raises(TypeError):
        VaccinationConfig(
            strategy="unknown"
        )


# ============================================================
# 6. ANALISE ESPACIAL
# ============================================================

def test_spatial_defaults():
    """Confere as escalas de contagem de caixas."""

    spatial = SpatialAnalysisConfig()

    assert spatial.box_sizes == (
        2, 4, 5, 8, 10, 16, 20
    )

    assert spatial.min_valid_scales == 4


def test_repeated_box_sizes():
    """Escalas duplicadas nao sao aceitas."""

    with pytest.raises(ValueError):
        SpatialAnalysisConfig(
            box_sizes=(2, 4, 4, 8)
        )


def test_unsorted_box_sizes():
    """As escalas devem estar em ordem crescente."""

    with pytest.raises(ValueError):
        SpatialAnalysisConfig(
            box_sizes=(8, 4, 2, 1)
        )


def test_invalid_spatial_scale_count():
    """A estimativa exige um numero minimo de escalas."""

    with pytest.raises(ValueError):
        SpatialAnalysisConfig(
            min_valid_scales=2
        )


# ============================================================
# 7. CONFIGURACAO GERAL DA SIMULACAO
# ============================================================

def test_default_simulation():
    """Confere a configuracao completa do projeto."""

    config = SimulationConfig()

    assert config.days == 180
    assert config.seed == 42
    assert config.grid.population == 6400

    assert (
        config.disease.initial_infectious
        + config.disease.initial_exposed
        <= config.grid.population
    )


def test_initial_cases_exceed_population():
    """Nao podemos iniciar com mais casos que individuos."""

    with pytest.raises(ValueError):
        SimulationConfig(
            disease=DiseaseConfig(
                initial_infectious=6401
            )
        )


def test_invalid_simulation_duration():
    """A simulacao precisa ter pelo menos um dia."""

    with pytest.raises(ValueError):
        SimulationConfig(days=0)


def test_spatial_scales_fit_grid():
    """As escalas espaciais precisam caber na grade."""

    with pytest.raises(ValueError):
        SimulationConfig(
            grid=GridConfig(
                rows=10,
                cols=10,
            )
        )


def test_small_grid_with_valid_scales():
    """Grades menores sao aceitas com escalas adequadas."""

    config = SimulationConfig(
        grid=GridConfig(
            rows=10,
            cols=10,
        ),
        spatial=SpatialAnalysisConfig(
            box_sizes=(1, 2, 5, 10),
            min_valid_scales=3,
        ),
    )

    assert config.grid.population == 100


def test_simulation_configuration_is_immutable():
    """Evita alteracoes acidentais durante os experimentos."""

    config = SimulationConfig()

    with pytest.raises(FrozenInstanceError):
        config.days = 200


# ============================================================
# 8. PLANO MONTE CARLO
# ============================================================

def test_default_experiment_plan():
    """Confere o planejamento de 360 simulacoes."""

    plan = ExperimentConfig()

    assert plan.replicates == 30

    assert plan.detection_delays == (
        0, 2, 5, 8
    )

    assert len(plan.strategies) == 3

    total = (
        len(plan.strategies)
        * len(plan.detection_delays)
        * plan.replicates
    )

    assert total == 360


def test_reproducible_replica_seeds():
    """A semente da replica independe da estrategia."""

    plan = ExperimentConfig(
        replicates=3,
        base_seed=100,
        seed_stride=17,
    )

    seeds = [
        plan.seed_for_replicate(i)
        for i in range(3)
    ]

    assert seeds == [100, 117, 134]

    assert plan.seed_for_replicate(1) == 117
    assert plan.seed_for_replicate(1) == 117


def test_invalid_replicate_index():
    """Indices de replicas fora do plano sao rejeitados."""

    plan = ExperimentConfig(
        replicates=3
    )

    with pytest.raises(ValueError):
        plan.seed_for_replicate(-1)

    with pytest.raises(IndexError):
        plan.seed_for_replicate(3)


def test_invalid_experiment_replicates():
    """O numero de replicas precisa ser positivo."""

    with pytest.raises(ValueError):
        ExperimentConfig(
            replicates=0
        )


def test_empty_detection_delays():
    """O experimento precisa definir atrasos de deteccao."""

    with pytest.raises(ValueError):
        ExperimentConfig(
            detection_delays=()
        )


# ============================================================
# 9. CONSTRUCAO DOS CENARIOS
# ============================================================

def test_make_scenario():
    """Confere a criacao de um cenario especifico."""

    scenario = make_scenario(
        strategy=VaccinationStrategy.RING,
        detection_delay_days=5,
        seed=123,
    )

    assert scenario.vaccination.strategy == VaccinationStrategy.RING
    assert scenario.detection.delay_days == 5
    assert scenario.seed == 123


def test_make_scenario_preserves_original():
    """Criar um cenario nao modifica a configuracao-base."""

    original = SimulationConfig()

    scenario = make_scenario(
        strategy=VaccinationStrategy.RANDOM,
        detection_delay_days=8,
        seed=999,
        base=original,
    )

    assert original.vaccination.strategy == VaccinationStrategy.NONE
    assert original.detection.delay_days == 2
    assert original.seed == 42

    assert scenario.vaccination.strategy == VaccinationStrategy.RANDOM
    assert scenario.detection.delay_days == 8
    assert scenario.seed == 999


def test_paired_scenarios_have_same_seed():
    """Comparacoes pareadas usam a mesma semente por replica."""

    plan = ExperimentConfig(
        replicates=3
    )

    for replicate in range(plan.replicates):

        seed = plan.seed_for_replicate(
            replicate
        )

        random_scenario = make_scenario(
            VaccinationStrategy.RANDOM,
            detection_delay_days=5,
            seed=seed,
        )

        ring_scenario = make_scenario(
            VaccinationStrategy.RING,
            detection_delay_days=5,
            seed=seed,
        )

        assert random_scenario.seed == ring_scenario.seed

        assert (
            random_scenario.detection.delay_days
            == ring_scenario.detection.delay_days
        )

        assert (
            random_scenario.disease
            == ring_scenario.disease
        )
