
"""Regras estocasticas de transicao S -> E -> I -> R.

O estado de cada celula e atualizado de maneira SINCRONA: todos os eventos
usam a grade no inicio do dia. Um individuo recem-exposto nao entra em I
no mesmo passo, e um individuo recem-infeccioso nao se recupera nesse passo.

A vacinacao e a deteccao serao gerenciadas por modulos especificos. Aqui,
protected_mask informa quais individuos ja estao sob protecao vacinal
no INICIO do passo. A eficacia reduz o risco de transmissao por contato,
sem curar pessoas que ja estejam nos estados E ou I.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import HealthState, SimulationConfig
from .grid import count_infectious_neighbors


@dataclass(frozen=True, slots=True)
class SEIRStepResult:
    """Nova grade e mascaras das transicoes ocorridas no dia."""

    states: np.ndarray
    new_exposed_mask: np.ndarray
    new_infectious_mask: np.ndarray
    new_recovered_mask: np.ndarray

    @property
    def new_exposures(self) -> int:
        """Numero de novas infeccoes (transicoes S -> E)."""
        return int(np.count_nonzero(self.new_exposed_mask))

    @property
    def new_infectious(self) -> int:
        """Numero de transicoes E -> I."""
        return int(np.count_nonzero(self.new_infectious_mask))

    @property
    def new_recoveries(self) -> int:
        """Numero de transicoes I -> R."""
        return int(np.count_nonzero(self.new_recovered_mask))


def infection_probability(
    infectious_neighbors: np.ndarray,
    beta: float,
    protected_mask: np.ndarray | None = None,
    vaccine_efficacy: float = 0.0,
) -> np.ndarray:
    """Calcula P(S -> E) por celula sob exposicoes independentes.

    Sem protecao: P = 1 - (1 - beta) ** k.
    Com protecao: P = 1 - (1 - beta * (1 - efficacy)) ** k.

    beta e a probabilidade de transmissao por contato infeccioso por dia;
    efficacy e uma reducao RELATIVA dessa probabilidade, nao uma fracao
    de individuos que fica permanentemente imune.
    """
    counts = np.asarray(infectious_neighbors)

    if counts.ndim != 2 or not np.issubdtype(
        counts.dtype, np.integer
    ):
        raise TypeError(
            "infectious_neighbors deve ser uma matriz 2D de inteiros."
        )

    if np.any(counts < 0):
        raise ValueError(
            "A contagem de vizinhos nao pode ser negativa."
        )

    if not np.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError(
            "beta deve estar entre 0 e 1."
        )

    if (
        not np.isfinite(vaccine_efficacy)
        or not 0.0 <= vaccine_efficacy <= 1.0
    ):
        raise ValueError(
            "vaccine_efficacy deve estar entre 0 e 1."
        )

    if protected_mask is None:
        per_contact_risk = beta

    else:
        protection = np.asarray(protected_mask)

        if (
            protection.dtype != np.bool_
            or protection.shape != counts.shape
        ):
            raise ValueError(
                "protected_mask deve ser booleana "
                "e ter o formato da grade."
            )

        per_contact_risk = np.where(
            protection,
            beta * (1.0 - vaccine_efficacy),
            beta,
        )

    return 1.0 - np.power(
        1.0 - per_contact_risk,
        counts,
    )


def step_seir(
    states: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
    protected_mask: np.ndarray | None = None,
) -> SEIRStepResult:
    """Executa um passo diario do SEIR e retorna eventos observaveis.

    Transicoes permitidas: S -> E, E -> I e I -> R.
    Pessoas R permanecem R.

    A protecao vacinal apenas altera S -> E;
    individuos E/I nao sao curados.

    Para favorecer comparacoes entre cenarios, tres matrizes aleatorias
    sao geradas em toda a grade a cada passo (uma por tipo de transicao).

    O simulador deve reservar este RNG somente para os eventos da doenca.
    """
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            "config deve ser uma instancia de SimulationConfig."
        )

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng deve ser uma instancia de numpy.random.Generator."
        )

    current = np.asarray(states)

    expected_shape = (
        config.grid.rows,
        config.grid.cols,
    )

    if current.ndim != 2 or current.shape != expected_shape:
        raise ValueError(
            f"states deve ter o formato {expected_shape}."
        )

    if not np.issubdtype(current.dtype, np.integer):
        raise TypeError(
            "states deve conter codigos inteiros dos estados SEIR."
        )

    if np.any(
        (current < HealthState.SUSCEPTIBLE)
        | (current > HealthState.RECOVERED)
    ):
        raise ValueError(
            "states possui codigos fora de S=0, E=1, I=2, R=3."
        )

    # Conta apenas os vizinhos infecciosos na grade atual.
    neighbors = count_infectious_neighbors(
        current,
        neighborhood=config.grid.neighborhood,
        periodic_boundary=config.grid.periodic_boundary,
    )

    # Calcula o risco de infeccao de cada celula.
    exposure_risk = infection_probability(
        neighbors,
        beta=config.disease.beta,
        protected_mask=protected_mask,
        vaccine_efficacy=config.vaccination.efficacy,
    )

    # Identifica os estados no inicio do dia.
    susceptible = (
        current == HealthState.SUSCEPTIBLE
    )

    exposed = (
        current == HealthState.EXPOSED
    )

    infectious = (
        current == HealthState.INFECTIOUS
    )

    # Todos os sorteios usam os estados ANTERIORES a este passo.
    newly_exposed = susceptible & (
        rng.random(current.shape) < exposure_risk
    )

    newly_infectious = exposed & (
        rng.random(current.shape) < config.disease.sigma
    )

    newly_recovered = infectious & (
        rng.random(current.shape) < config.disease.gamma
    )

    # Aplica as transicoes simultaneamente.
    updated = current.copy()

    updated[newly_exposed] = HealthState.EXPOSED

    updated[newly_infectious] = HealthState.INFECTIOUS

    updated[newly_recovered] = HealthState.RECOVERED

    return SEIRStepResult(
        states=updated,
        new_exposed_mask=newly_exposed,
        new_infectious_mask=newly_infectious,
        new_recovered_mask=newly_recovered,
    )
