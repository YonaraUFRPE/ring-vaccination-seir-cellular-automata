
"""Deteccao imperfeita e atrasada de casos em um automato celular SEIR.

Cada passo equivale a um dia. O dia 0 e o estado inicial da grade.
Casos inicialmente infecciosos sao considerados como tendo entrado em I no dia 0.

Ordem de chamadas em cada dia t:
    1. tracker.observe(states, day=t, config=..., rng=...)
    2. Aplicar a politica de vacinacao usando apenas os casos detectados.
    3. Executar step_seir(...) usando a grade do inicio do dia.
    4. tracker.register_new_infectious(step.new_infectious_mask, onset_day=t+1)
    5. Usar step.states como grade do proximo dia.

A deteccao nao altera o estado SEIR nem gera isolamento automaticamente.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DetectionConfig, HealthState


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Resumo da observacao epidemiologica de um dia."""

    day: int
    newly_detected_mask: np.ndarray
    active_detected_mask: np.ndarray
    cumulative_detected: int

    @property
    def new_detections(self) -> int:
        """Numero de casos identificados neste dia."""
        return int(np.count_nonzero(self.newly_detected_mask))

    @property
    def active_detections(self) -> int:
        """Casos identificados que continuam no estado I."""
        return int(np.count_nonzero(self.active_detected_mask))


class DetectionTracker:
    """Acompanha o inicio do periodo infeccioso e a deteccao dos casos.

    Somente individuos em I podem ser detectados. Apos atingir o atraso
    minimo, cada infeccioso ainda nao detectado tem probabilidade
    detection_probability de ser identificado em CADA dia elegivel.

    O mesmo individuo e identificado no maximo uma vez.
    """

    def __init__(self, initial_states: np.ndarray) -> None:
        states = self._validate_states(initial_states)

        self._shape = states.shape
        self._onset_day = np.full(
            self._shape, -1, dtype=np.int32
        )
        self._detected_day = np.full(
            self._shape, -1, dtype=np.int32
        )

        self._onset_day[
            states == HealthState.INFECTIOUS
        ] = 0

        self._last_observed_day = -1

    @staticmethod
    def _validate_states(states: np.ndarray) -> np.ndarray:
        arr = np.asarray(states)

        if (
            arr.ndim != 2
            or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(
                "states deve ser uma matriz 2D de inteiros SEIR."
            )

        if np.any(
            (arr < HealthState.SUSCEPTIBLE)
            | (arr > HealthState.RECOVERED)
        ):
            raise ValueError(
                "states deve conter apenas S=0, E=1, I=2, R=3."
            )

        return arr

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def cumulative_detected(self) -> int:
        """Total de pessoas detectadas ate o ultimo dia observado."""
        return int(
            np.count_nonzero(self._detected_day >= 0)
        )

    @property
    def onset_days(self) -> np.ndarray:
        """Dia de entrada em I (-1 se nunca entrou)."""
        return self._onset_day.copy()

    @property
    def detected_days(self) -> np.ndarray:
        """Dia da deteccao (-1 se nao detectado)."""
        return self._detected_day.copy()

    def register_new_infectious(
        self,
        new_infectious_mask: np.ndarray,
        onset_day: int,
    ) -> None:
        """Registra as transicoes E -> I.

        Se o SEIR foi atualizado durante o dia t,
        passar onset_day=t+1.

        Esses individuos so poderao ser observados no dia t+1.
        """
        mask = np.asarray(new_infectious_mask)

        if (
            mask.shape != self._shape
            or mask.dtype != np.bool_
        ):
            raise ValueError(
                "new_infectious_mask deve ser booleana "
                "e ter o formato da grade."
            )

        if (
            isinstance(onset_day, bool)
            or not isinstance(onset_day, int)
            or onset_day != self._last_observed_day + 1
        ):
            raise ValueError(
                "onset_day deve ser o dia imediatamente "
                "apos a ultima observacao."
            )

        if np.any(mask & (self._onset_day >= 0)):
            raise ValueError(
                "Tentativa de registrar novamente "
                "um inicio infeccioso."
            )

        self._onset_day[mask] = onset_day

    def observe(
        self,
        states: np.ndarray,
        day: int,
        config: DetectionConfig,
        rng: np.random.Generator,
    ) -> DetectionResult:
        """Realiza a observacao antes da transicao SEIR do dia.

        O atraso e contado desde a entrada em I.

        Com delay_days=0, um caso pode ser detectado
        no primeiro dia em que estiver infeccioso.

        Casos que ja sairam de I nao sao detectados
        retrospectivamente.

        O sorteio ocupa toda a grade para manter
        o consumo do gerador aleatorio consistente.
        """
        current = self._validate_states(states)

        if current.shape != self._shape:
            raise ValueError(
                "states deve ter o mesmo formato "
                "da grade inicial."
            )

        if not isinstance(config, DetectionConfig):
            raise TypeError(
                "config deve ser uma instancia "
                "de DetectionConfig."
            )

        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng deve ser numpy.random.Generator."
            )

        if (
            isinstance(day, bool)
            or not isinstance(day, int)
            or day != self._last_observed_day + 1
        ):
            raise ValueError(
                "A observacao deve ocorrer uma vez "
                "por dia, em ordem."
            )

        infectious = (
            current == HealthState.INFECTIOUS
        )

        if np.any(
            infectious
            & (
                (self._onset_day < 0)
                | (self._onset_day > day)
            )
        ):
            raise ValueError(
                "Ha infecciosos sem inicio registrado. "
                "Use register_new_infectious apos "
                "cada transicao E -> I."
            )

        eligible = (
            infectious
            & (self._detected_day < 0)
            & (
                (day - self._onset_day)
                >= config.delay_days
            )
        )

        random_draws = rng.random(self._shape)

        newly_detected = eligible & (
            random_draws
            < config.detection_probability
        )

        self._detected_day[newly_detected] = day

        active_detected = (
            infectious
            & (self._detected_day >= 0)
        )

        self._last_observed_day = day

        return DetectionResult(
            day=day,
            newly_detected_mask=newly_detected.copy(),
            active_detected_mask=active_detected.copy(),
            cumulative_detected=self.cumulative_detected,
        )
