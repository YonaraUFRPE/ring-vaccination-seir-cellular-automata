
"""Politicas reativas de vacinacao em grade SEIR: aleatoria e em anel.

Um passo corresponde a um dia. Este modulo nao consulta o estado SEIR
verdadeiro ao distribuir doses: conhece somente os casos detectados e o
historico de vacinacao. Doses aplicadas a pessoas em E/I nao curam infeccoes.

Ordem recomendada no simulador, para cada dia t:
    1. detections = detector.observe(states, t, ..., rng_detection)
    2. vaccines = vaccinator.vaccinate(
           t, detections.active_detected_mask, rng_vaccination,
           known_detected_mask=(detector.detected_days >= 0))
    3. step = step_seir(states, config, rng_disease,
                        protected_mask=vaccines.protected_mask)
    4. detector.register_new_infectious(step.new_infectious_mask, t + 1)

A protecao comeca no dia da dose + protection_delay_days e REDUZ o risco
por contato segundo a eficacia configurada. Nao significa imunidade absoluta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig, VaccinationStrategy
from .grid import ring_candidate_mask


@dataclass(frozen=True, slots=True)
class VaccinationDayResult:
    """Resultado de uma campanha no dia indicado."""

    day: int
    strategy: VaccinationStrategy
    campaign_active: bool
    newly_vaccinated_mask: np.ndarray
    protected_mask: np.ndarray
    doses_today: int
    total_doses: int

    @property
    def people_with_effect_active(self) -> int:
        """Pessoas com tempo minimo pos-dose atingido, nao necessariamente imunes."""
        return int(np.count_nonzero(self.protected_mask))


class VaccinationTracker:
    """Distribui doses sem consultar a infeccao verdadeira de cada celula.

    RANDOM: sorteia entre pessoas ainda nao vacinadas e nao diagnosticadas.
    RING: prioriza pessoas nao vacinadas em torno de casos I detectados.

    O primeiro caso detectado ativa as duas politicas reativas, se configurado.
    Ambas respeitam o MESMO teto de doses por dia e total, mas o uso efetivo
    pode diferir caso nao existam candidatos suficientes dentro dos aneis.
    """

    def __init__(self, config: SimulationConfig) -> None:
        if not isinstance(config, SimulationConfig):
            raise TypeError("config deve ser uma instancia de SimulationConfig.")

        self.config = config
        self._shape = (config.grid.rows, config.grid.cols)
        self._vaccinated_day = np.full(self._shape, -1, dtype=np.int32)
        self._last_day = -1
        self._total_doses = 0
        self._detection_seen = False

    @property
    def total_doses(self) -> int:
        return self._total_doses

    @property
    def vaccinated_days(self) -> np.ndarray:
        """Copia dos dias de vacinacao; -1 significa nunca vacinado."""
        return self._vaccinated_day.copy()

    def protected_mask(self, day: int) -> np.ndarray:
        """Indica onde o efeito vacinal ja esta ativo no inicio do dia.

        A mascara e passada a models.step_seir, que aplica a eficacia apenas
        aos suscetiveis. Pessoas expostas/infecciosas nao sao curadas.
        """
        if isinstance(day, bool) or not isinstance(day, int) or day < 0:
            raise ValueError("day deve ser um inteiro nao negativo.")

        return (
            (self._vaccinated_day >= 0)
            & ((day - self._vaccinated_day)
               >= self.config.vaccination.protection_delay_days)
        )

    def _validate_mask(self, mask: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(mask)
        if arr.shape != self._shape or arr.dtype != np.bool_:
            raise ValueError(
                f"{name} deve ser uma matriz booleana com formato {self._shape}."
            )
        return arr

    @staticmethod
    def _select_random(
        candidate_mask: np.ndarray,
        limit: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sorteia ate limit candidatos, sem reposicao."""
        selected = np.zeros_like(candidate_mask, dtype=bool)
        available = np.flatnonzero(candidate_mask)
        count = min(limit, available.size)
        if count == 0:
            return selected

        chosen = rng.choice(available, size=count, replace=False)
        selected.flat[chosen] = True
        return selected

    def vaccinate(
        self,
        day: int,
        active_detected_mask: np.ndarray,
        rng: np.random.Generator,
        known_detected_mask: np.ndarray | None = None,
    ) -> VaccinationDayResult:
        """Aplica doses do dia usando exclusivamente informacoes observaveis.

        active_detected_mask: casos diagnosticados ainda infecciosos.
        known_detected_mask: todos os casos ja diagnosticados, incluindo
            recuperados. Se omitida, assume somente os casos ativos conhecidos.

        Pessoas que nunca tiveram diagnostico conhecido podem receber vacina
        mesmo se, na realidade, estiverem em E/I. Isso consome uma dose,
        mas nao muda retroativamente o estado da infeccao.
        """
        if (
            isinstance(day, bool)
            or not isinstance(day, int)
            or day != self._last_day + 1
        ):
            raise ValueError("vaccinate deve ser chamada uma vez por dia, em ordem.")

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng deve ser numpy.random.Generator.")

        active = self._validate_mask(
            active_detected_mask, "active_detected_mask"
        )
        known = (
            active
            if known_detected_mask is None
            else self._validate_mask(known_detected_mask, "known_detected_mask")
        )
        if np.any(active & ~known):
            raise ValueError(
                "Todo caso ativo detectado deve constar em known_detected_mask."
            )

        self._detection_seen |= bool(np.any(known))
        settings = self.config.vaccination

        campaign_active = (
            settings.strategy != VaccinationStrategy.NONE
            and day >= settings.start_day
            and (not settings.start_after_first_detection or self._detection_seen)
        )
        selected = np.zeros(self._shape, dtype=bool)

        available_today = min(
            settings.doses_per_day,
            settings.max_total_doses - self._total_doses,
        )

        if campaign_active and available_today > 0:
            eligible = (self._vaccinated_day < 0) & ~known

            if settings.strategy == VaccinationStrategy.RANDOM:
                selected = self._select_random(
                    eligible, available_today, rng
                )

            elif settings.strategy == VaccinationStrategy.RING:
                spatial_candidates = ring_candidate_mask(
                    active,
                    radius=settings.ring_radius,
                    neighborhood=self.config.grid.neighborhood,
                    periodic_boundary=self.config.grid.periodic_boundary,
                )

                selected = self._select_random(
                    eligible & spatial_candidates,
                    available_today,
                    rng,
                )

                if settings.ring_fallback_random:
                    remaining = (
                        available_today
                        - int(np.count_nonzero(selected))
                    )

                    if remaining > 0:
                        selected |= self._select_random(
                            eligible & ~selected,
                            remaining,
                            rng,
                        )

            else:
                raise ValueError(
                    f"Estrategia desconhecida: {settings.strategy!r}"
                )

        count = int(np.count_nonzero(selected))

        self._vaccinated_day[selected] = day
        self._total_doses += count
        self._last_day = day

        return VaccinationDayResult(
            day=day,
            strategy=settings.strategy,
            campaign_active=campaign_active,
            newly_vaccinated_mask=selected.copy(),
            protected_mask=self.protected_mask(day),
            doses_today=count,
            total_doses=self._total_doses,
        )
