
"""Execucao reprodutivel dos experimentos Monte Carlo SEIR espaciais.

Compara sem vacinacao, vacinacao aleatoria e vacinacao em anel
para diferentes atrasos de deteccao e sementes pareadas.

Modo smoke: teste pequeno (nao usar no artigo).
Modo full: configuracao padrao de 30 replicas por cenario.

Os resultados sao de um modelo hipotetico, nao dados clinicos.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ExperimentConfig,
    GridConfig,
    SimulationConfig,
    VaccinationStrategy,
    make_scenario,
)
from .simulation import run_simulation
from .spatial import analyze_snapshots
from .statistics import (
    confidence_interval_95,
    compare_paired_strategies,
    summarize_scenarios,
)


DAILY_METRICS = (
    "S",
    "E",
    "I",
    "R",
    "new_exposures",
    "new_detections",
    "cumulative_infections",
    "cumulative_doses",
)

SPATIAL_PATTERNS = ("frontier", "active")


@dataclass(frozen=True, slots=True)
class ExperimentResults:
    """Tabelas prontas para inspecao, graficos e artigo."""

    runs: pd.DataFrame
    scenario_summary: pd.DataFrame
    paired_comparisons: pd.DataFrame
    daily: pd.DataFrame
    daily_summary: pd.DataFrame
    spatial: pd.DataFrame
    spatial_summary: pd.DataFrame
    output_dir: Path | None


def _default_snapshot_days(days: int) -> tuple[int, ...]:
    """Concentra observacoes no inicio, sem abandonar o fim."""
    checkpoints = (
        0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180
    )
    return tuple(
        sorted({
            d for d in (*checkpoints, days)
            if d <= days
        })
    )


def _aggregate_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Produz medias e IC95 das trajetorias diarias."""

    rows: list[dict] = []

    group_columns = [
        "strategy",
        "detection_delay_days",
        "day",
    ]

    for (strategy, delay, day), group in daily.groupby(
        group_columns,
        sort=True,
    ):
        for metric in DAILY_METRICS:

            stats = confidence_interval_95(
                group[metric]
            )

            rows.append({
                "strategy": strategy,
                "detection_delay_days": int(delay),
                "day": int(day),
                "metric": metric,
                **stats,
            })

    return pd.DataFrame.from_records(rows)


def _aggregate_spatial(
    spatial: pd.DataFrame,
) -> pd.DataFrame:
    """Resume dimensoes espaciais com controle de qualidade.

    Apenas ajustes com fit_status='ok' entram na
    media da dimensao. Todos os ajustes rejeitados
    permanecem registrados na tabela original.
    """

    rows: list[dict] = []

    columns = [
        "strategy",
        "detection_delay_days",
        "day",
        "pattern",
    ]

    for (
        strategy,
        delay,
        day,
        pattern,
    ), group in spatial.groupby(
        columns,
        sort=True,
    ):

        accepted = group.loc[
            (group["fit_status"] == "ok")
            & np.isfinite(
                group["dimension_boxcount"]
            )
        ]

        stats = confidence_interval_95(
            accepted["dimension_boxcount"]
        )

        rows.append({
            "strategy": strategy,
            "detection_delay_days": int(delay),
            "day": int(day),
            "pattern": pattern,
            "n_total": int(len(group)),
            "n_empty": int(
                (group["fit_status"] == "empty").sum()
            ),
            "n_fit_ok": int(len(accepted)),
            "n_discarded": int(
                len(group) - len(accepted)
            ),
            "mean_dimension": stats["mean"],
            "std_dimension": stats["std"],
            "ci95_low": stats["ci95_low"],
            "ci95_high": stats["ci95_high"],
        })

    return pd.DataFrame.from_records(rows)


def run_experiments(
    base_config: SimulationConfig | None = None,
    experiment_config: ExperimentConfig | None = None,
    *,
    snapshot_days: tuple[int, ...] | None = None,
    output_dir: str | Path = "experiments",
    save_results: bool = True,
    progress: bool = True,
) -> ExperimentResults:
    """Executa todas as estrategias, atrasos e replicas.

    O mesmo indice de replica usa a mesma semente
    nas estrategias e nos atrasos.

    O motor separa os geradores de inicializacao,
    doenca, deteccao e vacinacao.

    A comparacao pareada exige RING e RANDOM.
    """

    base = (
        base_config
        if base_config is not None
        else SimulationConfig()
    )

    plan = (
        experiment_config
        if experiment_config is not None
        else ExperimentConfig()
    )

    if not isinstance(base, SimulationConfig):
        raise TypeError(
            "base_config deve ser SimulationConfig."
        )

    if not isinstance(plan, ExperimentConfig):
        raise TypeError(
            "experiment_config deve ser ExperimentConfig."
        )

    required = {
        VaccinationStrategy.RING,
        VaccinationStrategy.RANDOM,
    }

    if not required.issubset(set(plan.strategies)):
        raise ValueError(
            "O experimento deve incluir RING e RANDOM."
        )

    if len(set(plan.strategies)) != len(plan.strategies):
        raise ValueError(
            "Ha estrategias repetidas no plano experimental."
        )

    if len(set(plan.detection_delays)) != len(
        plan.detection_delays
    ):
        raise ValueError(
            "Ha atrasos repetidos no plano experimental."
        )

    days = (
        _default_snapshot_days(base.days)
        if snapshot_days is None
        else tuple(snapshot_days)
    )

    if any(
        isinstance(d, bool)
        or not isinstance(d, int)
        or not 0 <= d <= base.days
        for d in days
    ):
        raise ValueError(
            "snapshot_days contem dias invalidos."
        )

    if len(set(days)) != len(days):
        raise ValueError(
            "snapshot_days nao deve conter repeticoes."
        )

    days = tuple(sorted(days))

    runs: list[dict] = []
    daily_frames: list[pd.DataFrame] = []
    spatial_frames: list[pd.DataFrame] = []

    total = (
        len(plan.detection_delays)
        * plan.replicates
        * len(plan.strategies)
    )

    finished = 0
    report_every = max(1, total // 10)

    # ==========================================
    # EXECUCAO DOS CENARIOS MONTE CARLO
    # ==========================================

    for delay in plan.detection_delays:

        for replicate in range(plan.replicates):

            seed = plan.seed_for_replicate(
                replicate
            )

            for strategy in plan.strategies:

                scenario = make_scenario(
                    strategy,
                    delay,
                    seed,
                    base=base,
                )

                result = run_simulation(
                    scenario,
                    snapshot_days=days,
                )

                # Indicadores finais da replica.
                runs.append({
                    **result.summary,
                    "replicate": replicate,
                    "beta": scenario.disease.beta,
                    "sigma": scenario.disease.sigma,
                    "gamma": scenario.disease.gamma,
                    "rows": scenario.grid.rows,
                    "cols": scenario.grid.cols,
                    "ring_radius": (
                        scenario.vaccination.ring_radius
                    ),
                    "vaccine_efficacy": (
                        scenario.vaccination.efficacy
                    ),
                    "protection_delay_days": (
                        scenario.vaccination.protection_delay_days
                    ),
                })

                # Serie temporal diaria.
                trajectory = result.history.copy()

                trajectory.insert(
                    0, "replicate", replicate
                )
                trajectory.insert(
                    1, "seed", seed
                )
                trajectory.insert(
                    2, "strategy", strategy.value
                )
                trajectory.insert(
                    3, "detection_delay_days", delay
                )

                daily_frames.append(trajectory)

                # Dimensao espacial por box-counting.
                for pattern in SPATIAL_PATTERNS:

                    spatial = analyze_snapshots(
                        result.snapshots,
                        scenario,
                        kind=pattern,
                    )

                    spatial.insert(
                        0, "replicate", replicate
                    )
                    spatial.insert(
                        1, "seed", seed
                    )
                    spatial.insert(
                        2, "strategy", strategy.value
                    )
                    spatial.insert(
                        3, "detection_delay_days", delay
                    )

                    spatial_frames.append(spatial)

                finished += 1

                if progress and (
                    finished == 1
                    or finished % report_every == 0
                    or finished == total
                ):
                    print(
                        f"Simulacoes concluidas: "
                        f"{finished}/{total}"
                    )

    # ==========================================
    # ORGANIZACAO DOS RESULTADOS
    # ==========================================

    run_table = pd.DataFrame.from_records(
        runs
    )

    daily_table = pd.concat(
        daily_frames,
        ignore_index=True,
    )

    spatial_table = pd.concat(
        spatial_frames,
        ignore_index=True,
    )

    # Medias, desvios-padrao e IC95.
    scenario_summary = summarize_scenarios(
        run_table
    )

    # Comparacao pareada: anel - aleatoria.
    paired_comparisons = (
        compare_paired_strategies(
            run_table
        )
    )

    # Resumos das series temporais.
    daily_summary = _aggregate_daily(
        daily_table
    )

    # Resumos das dimensoes espaciais.
    spatial_summary = _aggregate_spatial(
        spatial_table
    )

    # ==========================================
    # EXPORTACAO DOS ARQUIVOS
    # ==========================================

    saved_dir: Path | None = None

    if save_results:

        saved_dir = Path(output_dir)

        results_dir = (
            saved_dir / "results"
        )

        summaries_dir = (
            saved_dir / "summaries"
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        summaries_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        files = {
            results_dir / "simulation_runs.csv":
                run_table,

            results_dir / "daily_trajectories.csv":
                daily_table,

            results_dir / "spatial_measurements.csv":
                spatial_table,

            summaries_dir / "scenario_summary.csv":
                scenario_summary,

            summaries_dir / "paired_strategies.csv":
                paired_comparisons,

            summaries_dir / "daily_summary.csv":
                daily_summary,

            summaries_dir / "spatial_summary.csv":
                spatial_summary,
        }

        for path, table in files.items():
            table.to_csv(
                path,
                index=False,
                float_format="%.8g",
            )

        # Manifesto para reproduzir a configuracao.
        manifest = {
            "base_config": asdict(base),
            "experiment_config": asdict(plan),
            "snapshot_days": days,
            "spatial_patterns": SPATIAL_PATTERNS,
            "total_simulations": total,
            "note": (
                "Synthetic SEIR simulations; "
                "not calibrated clinical data."
            ),
        }

        manifest_path = (
            saved_dir / "experiment_manifest.json"
        )

        manifest_path.write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return ExperimentResults(
        runs=run_table,
        scenario_summary=scenario_summary,
        paired_comparisons=paired_comparisons,
        daily=daily_table,
        daily_summary=daily_summary,
        spatial=spatial_table,
        spatial_summary=spatial_summary,
        output_dir=saved_dir,
    )


def main() -> None:
    """Interface de linha de comando dos experimentos."""

    parser = argparse.ArgumentParser(
        description=(
            "Experimentos de vacinacao em anel "
            "versus aleatoria (SEIR)."
        )
    )

    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help=(
            "smoke = teste reduzido; "
            "full = 360 simulacoes padrao"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Diretorio raiz para CSVs "
            "e manifesto experimental."
        ),
    )

    args = parser.parse_args()

    if args.mode == "smoke":

        original = SimulationConfig()

        base = replace(
            original,
            grid=GridConfig(
                rows=20,
                cols=20,
            ),
            days=20,
        )

        plan = ExperimentConfig(
            detection_delays=(0, 5),
            replicates=2,
        )

        directory = (
            args.output_dir
            or "experiments/smoke_test"
        )

    else:

        base = SimulationConfig()
        plan = ExperimentConfig()

        directory = (
            args.output_dir
            or "experiments"
        )

    bundle = run_experiments(
        base_config=base,
        experiment_config=plan,
        output_dir=directory,
    )

    print(
        f"Total de simulacoes: {len(bundle.runs)}"
    )

    scenarios = bundle.scenario_summary.groupby(
        [
            "strategy",
            "detection_delay_days",
        ]
    )

    print(
        f"Cenarios: {len(scenarios)}"
    )

    print(
        f"Resultados salvos em: "
        f"{bundle.output_dir.resolve()}"
    )

    print("EXPERIMENTS OK!")


if __name__ == "__main__":
    main()
