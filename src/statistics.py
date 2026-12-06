
"""Estatisticas para experimentos Monte Carlo do automato celular SEIR.

Cada linha da tabela de entrada representa UMA simulacao, com colunas:
    replicate, seed, strategy, detection_delay_days, ...metricas...

As comparacoes de estrategias sao PAREADAS pela replica (e semente).
Intervalos de confianca de 95% usam a distribuicao t de Student,
assumindo replicas independentes e distribuicao amostral aproximadamente
normal. Para n < 2, o intervalo nao e estimado (NaN).

Os resultados descrevem apenas o modelo computacional hipotetico;
nao representam eficacia clinica ou efeito causal em populacoes reais.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

if TYPE_CHECKING:
    from .simulation import SimulationResult


GROUP_COLUMNS = (
    "strategy",
    "detection_delay_days",
)

IDENTITY_COLUMNS = (
    *GROUP_COLUMNS,
    "replicate",
)

DEFAULT_METRICS = (
    "cumulative_infections",
    "new_infections",
    "attack_rate",
    "peak_infectious",
    "peak_day",
    "total_detected",
    "doses_administered",
    "dose_utilization",
    "active_cases_at_end",
)


def results_to_dataframe(
    runs: Iterable[tuple[int, SimulationResult]],
) -> pd.DataFrame:
    """Converte (numero_da_replica, SimulationResult) em tabela.

    Exemplo:
        runs = [
            (0, run_simulation(c0)),
            (1, run_simulation(c1)),
        ]
        df = results_to_dataframe(runs)
    """
    rows: list[dict] = []

    for replicate, result in runs:

        if (
            isinstance(replicate, bool)
            or not isinstance(replicate, (int, np.integer))
            or replicate < 0
        ):
            raise ValueError(
                "replicate deve ser inteiro nao negativo."
            )

        summary = getattr(result, "summary", None)

        if not isinstance(summary, dict):
            raise TypeError(
                "Cada resultado deve conter um dicionario .summary."
            )

        row = dict(summary)

        if "replicate" in row:
            raise ValueError(
                "A coluna replicate deve vir de runs, nao de summary."
            )

        row["replicate"] = int(replicate)

        rows.append(row)

    if not rows:
        raise ValueError(
            "runs esta vazio: nao ha simulacoes para analisar."
        )

    frame = pd.DataFrame.from_records(rows)

    _validate_frame(frame)

    return (
        frame
        .sort_values(list(IDENTITY_COLUMNS))
        .reset_index(drop=True)
    )


def _validate_frame(frame: pd.DataFrame) -> None:
    """Confere a identidade unica e a integridade dos cenarios."""

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(
            "E necessario fornecer um DataFrame nao vazio."
        )

    missing = [
        col
        for col in IDENTITY_COLUMNS
        if col not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Colunas obrigatorias ausentes: {missing}."
        )

    if frame[list(IDENTITY_COLUMNS)].isna().any().any():
        raise ValueError(
            "Identificadores de cenarios nao podem ser nulos."
        )

    if frame.duplicated(list(IDENTITY_COLUMNS)).any():
        raise ValueError(
            "Ha replicas duplicadas no mesmo cenario. "
            "Cada (strategy, detection_delay_days, replicate) "
            "deve ser unico."
        )

    if frame["replicate"].map(
        lambda x: (
            isinstance(x, bool)
            or not isinstance(x, (int, np.integer))
            or x < 0
        )
    ).any():
        raise ValueError(
            "replicate deve conter inteiros nao negativos."
        )

    if frame["detection_delay_days"].map(
        lambda x: (
            isinstance(x, bool)
            or not isinstance(x, (int, np.integer))
            or x < 0
        )
    ).any():
        raise ValueError(
            "detection_delay_days deve conter inteiros >= 0."
        )

    if (
        "seed" in frame.columns
        and frame["seed"].isna().any()
    ):
        raise ValueError(
            "seed nao pode conter valores ausentes."
        )


def _check_metrics(
    frame: pd.DataFrame,
    metrics: Sequence[str],
) -> tuple[str, ...]:
    """Confere se as metricas solicitadas existem."""

    chosen = tuple(metrics)

    if not chosen:
        raise ValueError(
            "Selecione pelo menos uma metrica."
        )

    if len(set(chosen)) != len(chosen):
        raise ValueError(
            "metrics nao deve conter nomes repetidos."
        )

    missing = [
        metric
        for metric in chosen
        if metric not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Metricas ausentes: {missing}."
        )

    return chosen


def confidence_interval_95(
    values: Iterable[float],
) -> dict[str, int | float]:
    """Calcula media, desvio-padrao e IC95 bilateral t de Student.

    Valores NaN e None sao excluidos.
    Para uma unica observacao, a media existe,
    mas desvio-padrao e IC95 sao indefinidos.
    """

    numeric = pd.to_numeric(
        pd.Series(list(values)),
        errors="coerce",
    )

    arr = numeric.to_numpy(dtype=float)

    arr = arr[np.isfinite(arr)]

    n = int(arr.size)

    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "sem": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }

    mean = float(np.mean(arr))

    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": float("nan"),
            "sem": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }

    std = float(
        np.std(arr, ddof=1)
    )

    sem = std / np.sqrt(n)

    margin = float(
        student_t.ppf(
            0.975,
            df=n - 1,
        ) * sem
    )

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": float(sem),
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def summarize_scenarios(
    frame: pd.DataFrame,
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> pd.DataFrame:
    """Resume resultados por estrategia, atraso e metrica.

    Calcula:
        n: replicas com valor valido;
        mean: media;
        std: desvio-padrao amostral;
        sem: erro-padrao da media;
        ci95_low: limite inferior do IC95;
        ci95_high: limite superior do IC95.

    Cada replica possui o mesmo peso.
    """

    _validate_frame(frame)

    chosen = _check_metrics(
        frame,
        metrics,
    )

    rows: list[dict] = []

    groups = frame.groupby(
        list(GROUP_COLUMNS),
        sort=True,
    )

    for (strategy, delay), group in groups:

        for metric in chosen:

            stats = confidence_interval_95(
                group[metric]
            )

            rows.append({
                "strategy": strategy,
                "detection_delay_days": int(delay),
                "metric": metric,
                "n_total": int(len(group)),
                **stats,
            })

    return pd.DataFrame.from_records(rows)


def compare_paired_strategies(
    frame: pd.DataFrame,
    *,
    target: str = "ring",
    reference: str = "random",
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> pd.DataFrame:
    """Compara estrategias com MESMO atraso e MESMA replica.

    Diferenca calculada:
        target - reference

    Exemplo padrao:
        vacinacao em anel - vacinacao aleatoria

    Para cumulative_infections e peak_infectious,
    diferenca negativa favorece a estrategia target.

    Para doses_administered, a diferenca descreve
    apenas a quantidade de doses utilizadas.

    Exige conjuntos identicos de replicas e sementes
    entre as duas estrategias.
    """

    _validate_frame(frame)

    chosen = _check_metrics(
        frame,
        metrics,
    )

    if (
        not isinstance(target, str)
        or not isinstance(reference, str)
    ):
        raise TypeError(
            "target e reference devem ser strings."
        )

    if target == reference:
        raise ValueError(
            "target e reference precisam ser diferentes."
        )

    rows: list[dict] = []

    delays = sorted(
        frame["detection_delay_days"].unique()
    )

    for delay in delays:

        at_delay = frame.loc[
            frame["detection_delay_days"] == delay
        ]

        target_frame = at_delay.loc[
            at_delay["strategy"] == target
        ]

        reference_frame = at_delay.loc[
            at_delay["strategy"] == reference
        ]

        if target_frame.empty and reference_frame.empty:
            continue

        if target_frame.empty or reference_frame.empty:
            raise ValueError(
                f"Atraso {delay}: faltam simulacoes "
                f"para {target} ou {reference}."
            )

        target_replicates = set(
            target_frame["replicate"]
        )

        reference_replicates = set(
            reference_frame["replicate"]
        )

        if target_replicates != reference_replicates:
            raise ValueError(
                f"Atraso {delay}: replicas diferentes "
                "entre as estrategias. "
                "Complete as simulacoes antes de comparar."
            )

        selected = [
            "replicate",
            *chosen,
        ]

        if "seed" in frame.columns:
            selected.append("seed")

        paired = target_frame[selected].merge(
            reference_frame[selected],
            on="replicate",
            suffixes=(
                "_target",
                "_reference",
            ),
            validate="one_to_one",
        )

        # As duas estrategias devem usar a mesma
        # semente para cada replica correspondente.
        if "seed" in frame.columns:

            same_seeds = (
                paired["seed_target"]
                == paired["seed_reference"]
            )

            if not same_seeds.all():
                raise ValueError(
                    f"Atraso {delay}: uma ou mais "
                    "sementes nao coincidem entre "
                    "as replicas pareadas."
                )

        for metric in chosen:

            target_values = pd.to_numeric(
                paired[f"{metric}_target"],
                errors="coerce",
            ).to_numpy(dtype=float)

            reference_values = pd.to_numeric(
                paired[f"{metric}_reference"],
                errors="coerce",
            ).to_numpy(dtype=float)

            # Remove pares sem dados completos.
            valid = (
                np.isfinite(target_values)
                & np.isfinite(reference_values)
            )

            target_valid = target_values[valid]
            reference_valid = reference_values[valid]

            differences = (
                target_valid - reference_valid
            )

            stats = confidence_interval_95(
                differences
            )

            rows.append({
                "detection_delay_days": int(delay),
                "target": target,
                "reference": reference,
                "metric": metric,
                "n_total_pairs": int(len(paired)),
                "n_valid_pairs": int(stats["n"]),
                "mean_target": (
                    float(np.mean(target_valid))
                    if valid.any()
                    else float("nan")
                ),
                "mean_reference": (
                    float(np.mean(reference_valid))
                    if valid.any()
                    else float("nan")
                ),
                "mean_difference": stats["mean"],
                "std_difference": stats["std"],
                "ci95_low": stats["ci95_low"],
                "ci95_high": stats["ci95_high"],
            })

    return pd.DataFrame.from_records(rows)
