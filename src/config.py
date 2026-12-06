
"""Configuracoes do simulador epidemiologico SEIR espacial.

Projeto: Vacinacao em anel versus vacinacao aleatoria.

Todos os parametros epidemiologicos padrao sao HIPOTETICOS, definidos para
experimentos computacionais. Eles nao representam calibracao de uma doenca real.
Um passo da simulacao corresponde a um dia.

Este modulo nao executa simulacoes nem produz resultados.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum


class HealthState(IntEnum):
    """Estados epidemiologicos (vacinacao e deteccao sao atributos separados)."""

    SUSCEPTIBLE = 0
    EXPOSED = 1
    INFECTIOUS = 2
    RECOVERED = 3


class Neighborhood(str, Enum):
    """Geometria da vizinhanca na grade bidimensional."""

    MOORE = "moore"  # Oito vizinhos, incluindo diagonais.
    VON_NEUMANN = "von_neumann"  # Quatro vizinhos ortogonais.


class VaccinationStrategy(str, Enum):
    """Politicas comparadas sob o mesmo limite de doses."""

    NONE = "none"
    RANDOM = "random"
    RING = "ring"


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} deve estar entre 0 e 1; recebido: {value}.")


def _check_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} deve ser um inteiro maior ou igual a zero.")


@dataclass(frozen=True, slots=True)
class GridConfig:
    """Uma pessoa por celula, com posicao fixa ao longo da simulacao."""

    rows: int = 80
    cols: int = 80
    neighborhood: Neighborhood = Neighborhood.MOORE
    periodic_boundary: bool = True

    def __post_init__(self) -> None:
        _check_nonnegative_int("rows", self.rows)
        _check_nonnegative_int("cols", self.cols)
        if self.rows < 3 or self.cols < 3:
            raise ValueError("A grade deve ter pelo menos 3 linhas e 3 colunas.")
        if not isinstance(self.neighborhood, Neighborhood):
            raise TypeError("neighborhood deve ser um valor de Neighborhood.")

    @property
    def population(self) -> int:
        return self.rows * self.cols


@dataclass(frozen=True, slots=True)
class DiseaseConfig:
    """Probabilidades de transicao por dia para o modelo SEIR estocastico.

    beta: probabilidade de transmissao por vizinho infeccioso por dia.
          Sem vacinacao: P(S -> E) = 1 - (1 - beta) ** k_infectious.
    sigma: probabilidade diaria de transicao E -> I.
    gamma: probabilidade diaria de transicao I -> R.

    O tempo medio de permanencia no estado E/I e 1/sigma ou 1/gamma dias,
    respectivamente, quando a probabilidade e positiva (duracao geometrica).
    """

    beta: float = 0.12
    sigma: float = 1.0 / 3.0
    gamma: float = 1.0 / 7.0
    initial_infectious: int = 8
    initial_exposed: int = 0
    initial_placement: str = "central_cluster"

    def __post_init__(self) -> None:
        for name in ("beta", "sigma", "gamma"):
            _check_probability(name, getattr(self, name))
        _check_nonnegative_int("initial_infectious", self.initial_infectious)
        _check_nonnegative_int("initial_exposed", self.initial_exposed)
        if self.initial_placement not in {"central_cluster", "random"}:
            raise ValueError("initial_placement deve ser 'central_cluster' ou 'random'.")


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Deteccao observavel, diferente do estado infeccioso verdadeiro.

    O atraso e contado desde a entrada no estado I. Somente individuos
    ainda infecciosos podem ser detectados; a politica nao enxerga
    antecipadamente as pessoas em E nem as I ainda nao detectadas.
    A deteccao NAO provoca isolamento automatico.
    """

    delay_days: int = 2
    detection_probability: float = 1.0

    def __post_init__(self) -> None:
        _check_nonnegative_int("delay_days", self.delay_days)
        _check_probability("detection_probability", self.detection_probability)


@dataclass(frozen=True, slots=True)
class VaccinationConfig:
    """Regras compartilhadas de campanha e parametros da vacina.

    Ambas as estrategias reativas so podem iniciar a campanha apos
    existir pelo menos um caso detectado (mesmo gatilho temporal).
    Individuos nao detectados podem receber doses mesmo se estiverem
    em E/I, sem que isso reverta a infeccao. A protecao so modifica o
    risco futuro de infeccao de quem continua suscetivel.

    efficacy: reducao proporcional da susceptibilidade apos a espera.
    ring_radius: raio em celulas a partir de casos detectados.
    ring_fallback_random=False: doses nao utilizadas em aneis nao sao
    automaticamente distribuidas fora do anel.
    """

    strategy: VaccinationStrategy = VaccinationStrategy.NONE
    doses_per_day: int = 40
    max_total_doses: int = 640
    start_day: int = 0
    start_after_first_detection: bool = True
    efficacy: float = 0.85
    protection_delay_days: int = 7
    ring_radius: int = 2
    ring_fallback_random: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, VaccinationStrategy):
            raise TypeError("strategy deve ser um valor de VaccinationStrategy.")
        for name in (
            "doses_per_day", "max_total_doses", "start_day",
            "protection_delay_days", "ring_radius",
        ):
            _check_nonnegative_int(name, getattr(self, name))
        _check_probability("efficacy", self.efficacy)
        if self.ring_radius == 0 and self.strategy == VaccinationStrategy.RING:
            raise ValueError("A vacinacao em anel exige ring_radius >= 1.")


@dataclass(frozen=True, slots=True)
class SpatialAnalysisConfig:
    """Escalas candidatas para estimativa box-counting em grade finita.

    A dimensao sera calculada a partir da fronteira da regiao ativa
    (E ou I). O metodo deve registrar escalas aceitas e qualidade do
    ajuste; imagens irregulares nao serao tratadas como fractais por si.
    """

    box_sizes: tuple[int, ...] = (2, 4, 5, 8, 10, 16, 20)
    min_valid_scales: int = 4

    def __post_init__(self) -> None:
        if len(self.box_sizes) != len(set(self.box_sizes)):
            raise ValueError("box_sizes nao pode conter escalas repetidas.")
        if any(not isinstance(s, int) or s <= 0 for s in self.box_sizes):
            raise ValueError("Cada escala box-counting deve ser um inteiro positivo.")
        if tuple(sorted(self.box_sizes)) != self.box_sizes:
            raise ValueError("box_sizes deve estar em ordem crescente.")
        if self.min_valid_scales < 3 or self.min_valid_scales > len(self.box_sizes):
            raise ValueError("min_valid_scales deve estar entre 3 e o numero de escalas.")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Configuracao completa de uma simulacao individual."""

    grid: GridConfig = field(default_factory=GridConfig)
    disease: DiseaseConfig = field(default_factory=DiseaseConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    vaccination: VaccinationConfig = field(default_factory=VaccinationConfig)
    spatial: SpatialAnalysisConfig = field(default_factory=SpatialAnalysisConfig)
    days: int = 180
    seed: int = 42

    def __post_init__(self) -> None:
        _check_nonnegative_int("days", self.days)
        if self.days < 1:
            raise ValueError("days deve ser pelo menos 1.")
        _check_nonnegative_int("seed", self.seed)
        seeded = self.disease.initial_infectious + self.disease.initial_exposed
        if seeded > self.grid.population:
            raise ValueError("Infectados/expostos iniciais excedem a populacao.")
        if max(self.spatial.box_sizes) > min(self.grid.rows, self.grid.cols):
            raise ValueError("Escala box-counting maior que a menor dimensao da grade.")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Plano preliminar Monte Carlo, ainda sem resultados produzidos."""

    detection_delays: tuple[int, ...] = (0, 2, 5, 8)
    strategies: tuple[VaccinationStrategy, ...] = (
        VaccinationStrategy.NONE,
        VaccinationStrategy.RANDOM,
        VaccinationStrategy.RING,
    )
    replicates: int = 30
    base_seed: int = 20261206
    seed_stride: int = 1009

    def __post_init__(self) -> None:
        _check_nonnegative_int("replicates", self.replicates)
        if self.replicates < 1:
            raise ValueError("replicates deve ser pelo menos 1.")
        if not self.detection_delays:
            raise ValueError("Deve haver pelo menos um atraso de deteccao.")
        for delay in self.detection_delays:
            _check_nonnegative_int("detection_delay", delay)
        if not self.strategies or any(
            not isinstance(s, VaccinationStrategy) for s in self.strategies
        ):
            raise ValueError("strategies deve conter politicas validas.")
        _check_nonnegative_int("base_seed", self.base_seed)
        if self.seed_stride < 1:
            raise ValueError("seed_stride deve ser pelo menos 1.")

    def seed_for_replicate(self, replicate_index: int) -> int:
        """Mesma replica recebe a mesma semente em todos os cenarios.

        Isso permite comparacoes pareadas das condicoes iniciais. Mais
        adiante, o motor separara fluxos aleatorios por finalidade para
        evitar que mudancas de politica alterem a geracao da populacao.
        """
        _check_nonnegative_int("replicate_index", replicate_index)
        if replicate_index >= self.replicates:
            raise IndexError("replicate_index fora do intervalo de replicacoes.")
        return self.base_seed + self.seed_stride * replicate_index


def make_scenario(
    strategy: VaccinationStrategy,
    detection_delay_days: int,
    seed: int,
    *,
    base: SimulationConfig | None = None,
) -> SimulationConfig:
    """Cria um cenario sem modificar os objetos de configuracao originais."""
    if not isinstance(strategy, VaccinationStrategy):
        raise TypeError("strategy deve ser um valor de VaccinationStrategy.")
    base = base if base is not None else SimulationConfig()
    return replace(
        base,
        detection=replace(base.detection, delay_days=detection_delay_days),
        vaccination=replace(base.vaccination, strategy=strategy),
        seed=seed,
    )
