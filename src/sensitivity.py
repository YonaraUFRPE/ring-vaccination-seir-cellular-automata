
"""Analise de sensibilidade SEM repetir as simulacoes SEIR.

Executar na raiz do projeto:
    python -m src.sensitivity

Usa trajetorias e contagens de caixas das 360 simulacoes ja salvas.
Nao extrapola para dias >180 nem recalcula caixas em outras origens.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .statistics import (
    confidence_interval_95,
    compare_paired_strategies,
    summarize_scenarios,
)


DAYS = (90, 120, 150, 180)

TEMPORAL_METRICS = (
    "cumulative_infections",
    "attack_rate",
    "active_cases",
    "cumulative_doses",
)

SCALE_SETS = {
    "original": (2, 4, 5, 8, 10, 16, 20),
    "menores": (2, 4, 5, 8, 10),
    "maiores": (5, 8, 10, 16, 20),
}

KEY = (
    "strategy",
    "detection_delay_days",
    "replicate",
    "seed",
    "day",
    "pattern",
)


def _require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    name: str,
) -> None:
    """Verifica se os dados necessarios estao presentes."""

    missing = columns.difference(frame.columns)

    if missing:
        raise ValueError(
            f"{name}: colunas ausentes: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            f"{name}: arquivo vazio."
        )


# ============================================================
# 1. SENSIBILIDADE AO HORIZONTE TEMPORAL
# ============================================================

def temporal_analysis(
    daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara os dias 90, 120, 150 e 180 das mesmas replicas."""

    required = {
        "strategy",
        "detection_delay_days",
        "replicate",
        "seed",
        "day",
        "S",
        "E",
        "I",
        "R",
        "cumulative_infections",
        "cumulative_doses",
    }

    _require_columns(
        daily,
        required,
        "daily_trajectories.csv",
    )

    identifiers = [
        "strategy",
        "detection_delay_days",
        "replicate",
        "day",
    ]

    if daily.duplicated(identifiers).any():
        raise ValueError(
            "Existem dias duplicados por replica e cenario."
        )

    selected = daily.loc[
        daily["day"].isin(DAYS)
    ].copy()

    if set(selected["day"]) != set(DAYS):
        raise ValueError(
            f"Os CSVs devem conter todos os dias {DAYS}."
        )

    if selected["seed"].isna().any():
        raise ValueError(
            "Existem sementes ausentes."
        )

    groups = selected.groupby(
        identifiers[:-1]
    )

    if not groups["day"].nunique().eq(len(DAYS)).all():
        raise ValueError(
            "Algumas replicas nao possuem todos os dias."
        )

    if not groups["seed"].nunique().eq(1).all():
        raise ValueError(
            "A semente variou dentro da mesma replica."
        )

    population = selected[
        ["S", "E", "I", "R"]
    ].sum(axis=1)

    if (
        (population <= 0).any()
        or population.nunique() != 1
    ):
        raise ValueError(
            "A populacao nao foi conservada."
        )

    if not (
        selected["cumulative_infections"]
        == population - selected["S"]
    ).all():
        raise ValueError(
            "Contabilidade de infeccoes inconsistente."
        )

    selected["attack_rate"] = (
        selected["cumulative_infections"]
        / population
    )

    selected["active_cases"] = (
        selected["E"] + selected["I"]
    )

    summaries = []
    comparisons = []

    for day in DAYS:

        frame = selected.loc[
            selected["day"] == day
        ]

        summary = summarize_scenarios(
            frame,
            metrics=TEMPORAL_METRICS,
        )

        summary.insert(0, "day", day)

        summaries.append(summary)

        paired = compare_paired_strategies(
            frame,
            metrics=TEMPORAL_METRICS,
        )

        paired.insert(0, "day", day)

        comparisons.append(paired)

    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(comparisons, ignore_index=True),
    )


# ============================================================
# 2. SENSIBILIDADE DAS ESCALAS DO BOX-COUNTING
# ============================================================

def _fit_scale_set(
    occupied: int,
    counts: np.ndarray,
    scales: tuple[int, ...],
):
    """Reajusta a regressao usando caixas ja contabilizadas."""

    if occupied == 0:
        return (
            float("nan"),
            float("nan"),
            "empty",
        )

    if (
        len(scales) < 4
        or not np.all(np.isfinite(counts))
        or np.any(counts <= 0)
    ):
        return (
            float("nan"),
            float("nan"),
            "insufficient_scales",
        )

    if np.ptp(counts) == 0:
        return (
            float("nan"),
            float("nan"),
            "constant_box_count",
        )

    x = np.log(
        1 / np.asarray(scales, dtype=float)
    )

    y = np.log(counts)

    dimension, intercept = np.polyfit(
        x,
        y,
        1,
    )

    predicted = (
        dimension * x + intercept
    )

    residual = np.sum(
        (y - predicted) ** 2
    )

    total = np.sum(
        (y - y.mean()) ** 2
    )

    r_squared = 1 - float(
        residual
    ) / float(total)

    if not (0 <= dimension <= 2):
        status = "outside_2d_range"

    elif r_squared < 0.95:
        status = "weak_fit"

    else:
        status = "ok"

    return (
        float(dimension),
        float(r_squared),
        status,
    )


def spatial_analysis(
    spatial: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara a regressao original com dois conjuntos de escalas.

    Nao altera as mascaras, as caixas ou a origem de contagem.
    """

    required = set(KEY) | {
        "occupied_cells",
        "dimension_boxcount",
        "fit_status",
    }

    required |= {
        f"boxes_{size}"
        for sizes in SCALE_SETS.values()
        for size in sizes
    }

    _require_columns(
        spatial,
        required,
        "spatial_measurements.csv",
    )

    if spatial.duplicated(list(KEY)).any():
        raise ValueError(
            "Existem medicoes espaciais duplicadas."
        )

    records = []

    for record in spatial.itertuples(index=False):

        identity = {
            column: getattr(record, column)
            for column in KEY
        }

        for name, scales in SCALE_SETS.items():

            counts = np.asarray(
                [
                    getattr(record, f"boxes_{size}")
                    for size in scales
                ],
                dtype=float,
            )

            dimension, r_squared, status = (
                _fit_scale_set(
                    record.occupied_cells,
                    counts,
                    scales,
                )
            )

            # Auditoria: o conjunto original precisa
            # reproduzir o resultado anteriormente salvo.
            if name == "original":

                same_dimension = np.isclose(
                    dimension,
                    record.dimension_boxcount,
                    rtol=0,
                    atol=1e-6,
                    equal_nan=True,
                )

                if (
                    status != record.fit_status
                    or not same_dimension
                ):
                    raise ValueError(
                        "A regressao original nao foi reproduzida."
                    )

            records.append({
                **identity,
                "scale_set": name,
                "dimension": dimension,
                "r_squared": r_squared,
                "fit_status": status,
            })

    fitted = pd.DataFrame(records)

    group_cols = [
        "strategy",
        "detection_delay_days",
        "pattern",
        "scale_set",
    ]

    summary_rows = []

    for group_key, group in fitted.groupby(
        group_cols,
        sort=True,
    ):

        accepted = group.loc[
            group["fit_status"] == "ok",
            "dimension",
        ]

        stats = confidence_interval_95(
            accepted
        )

        summary_rows.append({
            **dict(zip(group_cols, group_key)),
            "n_total": len(group),
            "n_fit_ok": len(accepted),
            "percent_fit_ok": (
                100 * len(accepted) / len(group)
            ),
            "mean_dimension": stats["mean"],
            "ci95_low": stats["ci95_low"],
            "ci95_high": stats["ci95_high"],
        })

    # Compara dimensoes somente quando
    # os dois conjuntos possuem ajustes aceitos.
    wide_dim = fitted.pivot(
        index=list(KEY),
        columns="scale_set",
        values="dimension",
    )

    wide_status = fitted.pivot(
        index=list(KEY),
        columns="scale_set",
        values="fit_status",
    )

    comparisons = []

    for subset in ("menores", "maiores"):

        valid = (
            (wide_status["original"] == "ok")
            & (wide_status[subset] == "ok")
        )

        differences = (
            wide_dim[subset]
            - wide_dim["original"]
        ).abs()

        table = differences[valid].rename(
            "absolute_difference"
        ).reset_index()

        for (
            strategy,
            delay,
            pattern,
        ), group in table.groupby(
            [
                "strategy",
                "detection_delay_days",
                "pattern",
            ],
            sort=True,
        ):

            comparisons.append({
                "strategy": strategy,
                "detection_delay_days": delay,
                "pattern": pattern,
                "scale_set": subset,
                "n_both_ok": len(group),
                "mean_absolute_dimension_change": (
                    group["absolute_difference"].mean()
                ),
                "median_absolute_dimension_change": (
                    group["absolute_difference"].median()
                ),
            })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(comparisons),
    )


# ============================================================
# 3. LEITURA E EXPORTACAO
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Sensibilidade temporal e espacial "
            "dos experimentos SEIR."
        )
    )

    parser.add_argument(
        "--input-dir",
        default="experiments",
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/sensitivity",
    )

    args = parser.parse_args()

    root = Path(args.input_dir)

    daily_file = (
        root
        / "results"
        / "daily_trajectories.csv"
    )

    spatial_file = (
        root
        / "results"
        / "spatial_measurements.csv"
    )

    for path in (
        daily_file,
        spatial_file,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Nao encontrei: {path}"
            )

    temporal_summary, temporal_paired = (
        temporal_analysis(
            pd.read_csv(daily_file)
        )
    )

    spatial_summary, spatial_agreement = (
        spatial_analysis(
            pd.read_csv(spatial_file)
        )
    )

    output = Path(args.output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "temporal_summary.csv": temporal_summary,
        "temporal_paired.csv": temporal_paired,
        "spatial_scale_summary.csv": spatial_summary,
        "spatial_scale_agreement.csv": spatial_agreement,
    }

    for filename, frame in outputs.items():

        target = output / filename

        frame.to_csv(
            target,
            index=False,
            float_format="%.8g",
        )

        print(
            f"Arquivo gerado: {target}"
        )

    main_metric = temporal_paired.loc[
        temporal_paired["metric"]
        == "cumulative_infections",
        [
            "day",
            "detection_delay_days",
            "mean_difference",
            "ci95_low",
            "ci95_high",
        ],
    ].sort_values(
        [
            "detection_delay_days",
            "day",
        ]
    )

    print(
        "\nDiferenca pareada de infeccoes "
        "(anel - aleatoria):"
    )

    print(
        main_metric.round(2).to_string(
            index=False
        )
    )

    print("\nSENSITIVITY OK!")


if __name__ == "__main__":
    main()
