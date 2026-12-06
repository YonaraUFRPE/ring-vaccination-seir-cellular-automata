
"""Motor integrado do automato celular SEIR com deteccao e vacinacao.

Cada passo representa um dia. No inicio do dia t, a ordem e:
    1. Detectar casos que estao em I e satisfazem o atraso.
    2. Aplicar a politica vacinal com informacoes observadas.
    3. Executar simultaneamente as transicoes S->E, E->I, I->R.
    4. Registrar novos infecciosos com inicio no dia t+1.

O historico inclui o estado inicial (day=0) e os estados apos cada
transicao (day=1,...,days). Os eventos da linha day=t+1 aconteceram
DURANTE o dia t, registrado na coluna event_day. No estado inicial,
event_day=-1 e os contadores de novos eventos sao zero.

Os parametros sao hipoteticos; nao existe calibracao clinica neste modulo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .config import HealthState, SimulationConfig
from .detection import DetectionTracker
from .grid import initialize_grid
from .models import step_seir
from .vaccination import VaccinationTracker


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Historico epidemiologico, indicadores e mapas de uma simulacao."""

    config: SimulationConfig
    history: pd.DataFrame
    summary: dict[str, int | float | str | None]
    final_states: np.ndarray
    snapshots: dict[int, np.ndarray]
    detected_days: np.ndarray
    vaccinated_days: np.ndarray


def _count_states(states: np.ndarray) -> dict[str, int]:
    """Conta individuos por compartimento, sem modificar a grade."""
    return {
        "S": int(np.count_nonzero(states == HealthState.SUSCEPTIBLE)),
        "E": int(np.count_nonzero(states == HealthState.EXPOSED)),
        "I": int(np.count_nonzero(states == HealthState.INFECTIOUS)),
        "R": int(np.count_nonzero(states == HealthState.RECOVERED)),
    }


def run_simulation(
    config: SimulationConfig | None = None,
    *,
    snapshot_days: Iterable[int] = (),
) -> SimulationResult:
    """Executa uma trajetoria completa do SEIR com politicas reativas.

    Cada semente gera quatro fluxos pseudoaleatorios independentes:
    populacao inicial, evolucao da doenca, deteccao e vacinacao.

    Assim, alterar a politica nao altera o sorteio da populacao inicial
    nem o consumo de numeros aleatorios pelo modulo epidemiologico.

    snapshot_days permite salvar copias da grade em dias selecionados
    para visualizacao e analise espacial posterior.

    Nenhum CSV e salvo automaticamente; a persistencia sera definida
    no modulo de experimentos.
    """
    if config is None:
        config = SimulationConfig()

    if not isinstance(config, SimulationConfig):
        raise TypeError("config deve ser SimulationConfig.")

    requested_days: set[int] = set()

    for selected_day in snapshot_days:
        if (
            isinstance(selected_day, bool)
            or not isinstance(selected_day, int)
            or not 0 <= selected_day <= config.days
        ):
            raise ValueError(
                f"snapshot_days aceita apenas inteiros de 0 a {config.days}."
            )

        requested_days.add(selected_day)

    # Quatro geradores separados garantem melhor reprodutibilidade.
    seed_init, seed_disease, seed_detection, seed_vaccine = (
        np.random.SeedSequence(config.seed).spawn(4)
    )

    rng_init = np.random.default_rng(seed_init)
    rng_disease = np.random.default_rng(seed_disease)
    rng_detection = np.random.default_rng(seed_detection)
    rng_vaccine = np.random.default_rng(seed_vaccine)

    # Inicializa a populacao e os controladores.
    states = initialize_grid(config, rng_init)

    detector = DetectionTracker(states)
    vaccinator = VaccinationTracker(config)

    population = config.grid.population

    initial_infections = (
        config.disease.initial_exposed
        + config.disease.initial_infectious
    )

    cumulative_infections = initial_infections

    # Armazena mapas espaciais somente nos dias solicitados.
    snapshots: dict[int, np.ndarray] = {}

    if 0 in requested_days:
        snapshots[0] = states.copy()

    # Primeiro registro: populacao antes da simulacao.
    records: list[dict[str, int]] = [{
        "day": 0,
        "event_day": -1,
        **_count_states(states),
        "new_exposures": 0,
        "new_infectious": 0,
        "new_recoveries": 0,
        "new_detections": 0,
        "active_detections": 0,
        "cumulative_detections": 0,
        "doses_today": 0,
        "cumulative_doses": 0,
        "vaccine_effect_active": 0,
        "cumulative_infections": cumulative_infections,
    }]

    # =====================================================
    # LOOP PRINCIPAL DA SIMULACAO
    # =====================================================

    for day in range(config.days):

        # 1. Identificar casos observaveis no inicio do dia.
        detections = detector.observe(
            states,
            day,
            config.detection,
            rng_detection,
        )

        # 2. Distribuir vacinas usando apenas informacoes conhecidas.
        vaccination = vaccinator.vaccinate(
            day=day,
            active_detected_mask=detections.active_detected_mask,
            known_detected_mask=(detector.detected_days >= 0),
            rng=rng_vaccine,
        )

        # 3. Aplicar simultaneamente as regras do modelo SEIR.
        step = step_seir(
            states,
            config,
            rng_disease,
            protected_mask=vaccination.protected_mask,
        )

        # 4. Registrar quando os novos infecciosos entraram em I.
        detector.register_new_infectious(
            step.new_infectious_mask,
            onset_day=day + 1,
        )

        # 5. Atualizar os estados e o total acumulado de infeccoes.
        states = step.states

        cumulative_infections += step.new_exposures

        counts = _count_states(states)

        # Validacao: a populacao nunca pode aumentar ou diminuir.
        if sum(counts.values()) != population:
            raise RuntimeError(
                "A populacao nao foi conservada."
            )

        # No modelo sem reinfeccao, cada S perdido vira uma infeccao.
        if cumulative_infections != population - counts["S"]:
            raise RuntimeError(
                "Inconsistencia na contagem de infeccoes acumuladas."
            )

        # Casos detectados que continuam infecciosos apos o passo.
        known_detections = detector.detected_days >= 0

        active_detected = int(
            np.count_nonzero(
                known_detections
                & (states == HealthState.INFECTIOUS)
            )
        )

        # 6. Registrar indicadores do dia.
        records.append({
            "day": day + 1,
            "event_day": day,
            **counts,
            "new_exposures": step.new_exposures,
            "new_infectious": step.new_infectious,
            "new_recoveries": step.new_recoveries,
            "new_detections": detections.new_detections,
            "active_detections": active_detected,
            "cumulative_detections": detections.cumulative_detected,
            "doses_today": vaccination.doses_today,
            "cumulative_doses": vaccination.total_doses,
            "vaccine_effect_active": int(
                np.count_nonzero(
                    vaccinator.protected_mask(day + 1)
                )
            ),
            "cumulative_infections": cumulative_infections,
        })

        # 7. Guardar mapa espacial quando solicitado.
        if day + 1 in requested_days:
            snapshots[day + 1] = states.copy()

    # =====================================================
    # ORGANIZACAO DOS RESULTADOS
    # =====================================================

    history = pd.DataFrame.from_records(records)

    # Pico de casos infecciosos.
    peak_index = int(history["I"].idxmax())

    # Primeiro dia em que houve deteccao.
    detection_rows = history[
        history["new_detections"] > 0
    ]

    first_detection_day = (
        int(detection_rows["event_day"].iloc[0])
        if not detection_rows.empty
        else None
    )

    # Primeiro dia sem individuos expostos ou infecciosos.
    extinction_rows = history[
        (history["E"] == 0)
        & (history["I"] == 0)
    ]

    extinction_day = (
        int(extinction_rows["day"].iloc[0])
        if not extinction_rows.empty
        else None
    )

    # Indicadores consolidados.
    summary: dict[str, int | float | str | None] = {
        "seed": config.seed,
        "strategy": config.vaccination.strategy.value,
        "detection_delay_days": config.detection.delay_days,
        "population": population,
        "simulation_days": config.days,
        "initial_infections": initial_infections,
        "new_infections": (
            cumulative_infections - initial_infections
        ),
        "cumulative_infections": cumulative_infections,
        "attack_rate": cumulative_infections / population,
        "peak_infectious": int(
            history.loc[peak_index, "I"]
        ),
        "peak_day": int(
            history.loc[peak_index, "day"]
        ),
        "first_detection_day": first_detection_day,
        "total_detected": detector.cumulative_detected,
        "doses_administered": vaccinator.total_doses,
        "max_total_doses": (
            config.vaccination.max_total_doses
        ),
        "dose_utilization": (
            vaccinator.total_doses
            / config.vaccination.max_total_doses
            if config.vaccination.max_total_doses > 0
            else 0.0
        ),
        "extinction_day": extinction_day,
        "active_cases_at_end": int(
            history.iloc[-1]["E"]
            + history.iloc[-1]["I"]
        ),
    }

    return SimulationResult(
        config=config,
        history=history,
        summary=summary,
        final_states=states.copy(),
        snapshots=snapshots,
        detected_days=detector.detected_days,
        vaccinated_days=vaccinator.vaccinated_days,
    )
