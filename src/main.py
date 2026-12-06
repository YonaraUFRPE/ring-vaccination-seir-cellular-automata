
"""Ponto de entrada do projeto de vacinacao em anel versus aleatoria.

Execute sempre a partir da raiz do repositorio:
    python -m src.main --mode demo
    python -m src.main --mode smoke
    python -m src.main --mode experiments
    python -m src.main --mode figures
    python -m src.main --mode all

Modos:
    demo        Simulacao individual, exporta CSV e imagem exploratoria.
    smoke       12 simulacoes reduzidas e sete figuras de teste.
    experiments 360 simulacoes padrao, sem gerar figuras.
    figures     Gera figuras usando CSVs completos existentes.
    all         Experimentos completos seguidos de figuras.

O modo demo e o smoke NAO produzem resultados para publicacao.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .config import (
    ExperimentConfig,
    GridConfig,
    SimulationConfig,
    VaccinationStrategy,
    make_scenario,
)
from .experiments import run_experiments
from .simulation import SimulationResult, run_simulation
from .spatial import analyze_snapshots


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def positive_int(text: str) -> int:
    """Tipo argparse: aceita apenas inteiros maiores que zero."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Informe um numero inteiro."
        ) from exc

    if value < 1:
        raise argparse.ArgumentTypeError(
            "O valor deve ser maior que zero."
        )

    return value


def nonnegative_int(text: str) -> int:
    """Tipo argparse: aceita inteiros a partir de zero."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Informe um numero inteiro."
        ) from exc

    if value < 0:
        raise argparse.ArgumentTypeError(
            "O valor nao pode ser negativo."
        )

    return value


def plot_demo(
    result: SimulationResult,
    output_file: Path,
) -> None:
    """Salva uma figura para conferir uma simulacao individual."""

    history = result.history
    states = result.final_states

    fig, (ax_curve, ax_grid) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )

    compartments = {
        "S": ("Suscetiveis", "#64748B"),
        "E": ("Expostos", "#D9A227"),
        "I": ("Infecciosos", "#D55E00"),
        "R": ("Recuperados", "#18866E"),
    }

    # Curvas dos quatro compartimentos.
    for column, (label, color) in compartments.items():
        ax_curve.plot(
            history["day"],
            history[column],
            label=label,
            color=color,
        )

    ax_curve.set_title(
        "Evolucao epidemiologica"
    )

    ax_curve.set_xlabel(
        "Dia simulado"
    )

    ax_curve.set_ylabel(
        "Numero de individuos"
    )

    ax_curve.set_xlim(
        0,
        int(history["day"].max()),
    )

    ax_curve.set_ylim(bottom=0)
    ax_curve.grid(alpha=0.18)
    ax_curve.legend(frameon=False)

    # Mapa espacial dos estados SEIR no ultimo dia.
    palette = ListedColormap([
        compartments[k][1]
        for k in "SEIR"
    ])

    ax_grid.imshow(
        states,
        cmap=palette,
        vmin=-0.5,
        vmax=3.5,
        interpolation="nearest",
    )

    ax_grid.set_title(
        "Distribuicao espacial no dia final"
    )

    ax_grid.set_xlabel(
        "Coluna da grade"
    )

    ax_grid.set_ylabel(
        "Linha da grade"
    )

    ax_grid.legend(
        handles=[
            Patch(
                facecolor=compartments[k][1],
                label=k,
            )
            for k in "SEIR"
        ],
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=False,
    )

    fig.suptitle(
        "DEMONSTRACAO - dados sinteticos; nao usar no artigo",
        fontsize=12,
    )

    fig.tight_layout()

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_file,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_demo(args: argparse.Namespace) -> None:
    """Executa uma simulacao individual e salva os resultados."""

    base = replace(
        SimulationConfig(),
        days=args.days,
    )

    config = make_scenario(
        VaccinationStrategy(args.strategy),
        detection_delay_days=(
            args.delay
            if args.delay is not None
            else 2
        ),
        seed=args.seed,
        base=base,
    )

    days_to_save = tuple(sorted({
        day
        for day in (
            0, 5, 10, 20, 30, config.days
        )
        if day <= config.days
    }))

    result = run_simulation(
        config,
        snapshot_days=days_to_save,
    )

    data_dir = (
        PROJECT_ROOT / "experiments" / "demo"
    )

    image_dir = (
        PROJECT_ROOT / "figures" / "demo"
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = (
        data_dir / "demo_history.csv"
    )

    summary_path = (
        data_dir / "demo_summary.json"
    )

    spatial_path = (
        data_dir / "demo_spatial.csv"
    )

    figure_path = (
        image_dir / "demo_seir.png"
    )

    # Exportar historico.
    result.history.to_csv(
        history_path,
        index=False,
    )

    # Exportar indicadores consolidados.
    summary_path.write_text(
        json.dumps(
            result.summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Exportar dimensao espacial.
    analyze_snapshots(
        result.snapshots,
        config,
        kind="frontier",
    ).to_csv(
        spatial_path,
        index=False,
    )

    # Gerar figura exploratoria.
    plot_demo(
        result,
        figure_path,
    )

    print("\n=== DEMONSTRACAO INDIVIDUAL ===")

    print(
        f"Estrategia: {config.vaccination.strategy.value}"
    )

    print(
        f"Atraso na deteccao: "
        f"{config.detection.delay_days} dias"
    )

    print(
        f"Semente: {config.seed} | Dias: {config.days}"
    )

    print(
        f"Populacao: {config.grid.population}"
    )

    print(
        f"Infeccoes acumuladas: "
        f"{result.summary['cumulative_infections']}"
    )

    print(
        f"Pico de infecciosos: "
        f"{result.summary['peak_infectious']}"
    )

    print(
        f"Doses aplicadas: "
        f"{result.summary['doses_administered']}"
    )

    print("\nUltimos dias da simulacao:")

    print(
        result.history[
            [
                "day",
                "S",
                "E",
                "I",
                "R",
                "cumulative_doses",
            ]
        ]
        .tail(5)
        .to_string(index=False)
    )

    print(f"\nCSV: {history_path}")
    print(f"Resumo: {summary_path}")
    print(f"Analise espacial: {spatial_path}")
    print(f"Figura: {figure_path}")

    print("DEMO OK!")


def run_smoke(args: argparse.Namespace) -> None:
    """Teste reduzido: 3 estrategias x 2 atrasos x 2 replicas."""

    from .visualization import generate_figures

    base = replace(
        SimulationConfig(),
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

    data_dir = (
        PROJECT_ROOT / "experiments" / "smoke_test"
    )

    figure_dir = (
        PROJECT_ROOT / "figures" / "smoke_test"
    )

    result = run_experiments(
        base_config=base,
        experiment_config=plan,
        output_dir=data_dir,
    )

    figures = generate_figures(
        input_dir=data_dir,
        output_dir=figure_dir,
        delay=None,
        pattern=args.pattern,
        file_format=args.figure_format,
    )

    if len(result.runs) != 12:
        raise RuntimeError(
            "O teste reduzido deveria ter 12 simulacoes."
        )

    print("\n=== TESTE DE INTEGRACAO ===")

    print(
        f"Simulacoes: {len(result.runs)}"
    )

    print(
        f"Arquivos de figuras: {len(figures)}"
    )

    print(
        f"CSV: {data_dir}"
    )

    print(
        f"Figuras: {figure_dir}"
    )

    print(
        "ATENCAO: resultados de teste, "
        "nao utilizar no artigo."
    )

    print("SMOKE OK!")


def run_full_experiments() -> None:
    """Executa os experimentos completos predefinidos."""

    data_dir = (
        PROJECT_ROOT / "experiments"
    )

    result = run_experiments(
        base_config=SimulationConfig(),
        experiment_config=ExperimentConfig(),
        output_dir=data_dir,
    )

    expected = 3 * 4 * 30

    if len(result.runs) != expected:
        raise RuntimeError(
            f"Esperadas {expected} simulacoes completas."
        )

    print(
        f"\nSimulacoes completas: {len(result.runs)}"
    )

    print(
        f"Resultados: {data_dir}"
    )

    print("EXPERIMENTS OK!")


def run_full_figures(
    args: argparse.Namespace,
) -> None:
    """Gera figuras dos experimentos completos existentes."""

    from .visualization import generate_figures

    data_dir = (
        PROJECT_ROOT / "experiments"
    )

    figure_dir = (
        PROJECT_ROOT / "figures"
    )

    figures = generate_figures(
        input_dir=data_dir,
        output_dir=figure_dir,
        delay=args.delay,
        pattern=args.pattern,
        file_format=args.figure_format,
    )

    print(
        f"\nArquivos de figuras: {len(figures)}"
    )

    print(
        f"Figuras: {figure_dir}"
    )

    print("FIGURES OK!")


def build_parser() -> argparse.ArgumentParser:
    """Configura os argumentos aceitos pelo terminal."""

    parser = argparse.ArgumentParser(
        description=(
            "Simulacao SEIR espacial: "
            "vacinacao em anel vs. aleatoria."
        )
    )

    parser.add_argument(
        "--mode",
        choices=(
            "demo",
            "smoke",
            "experiments",
            "figures",
            "all",
        ),
        default="demo",
        help=(
            "demo (padrao), smoke, "
            "experiments, figures ou all."
        ),
    )

    parser.add_argument(
        "--strategy",
        choices=(
            "none",
            "random",
            "ring",
        ),
        default="ring",
        help=(
            "Estrategia para --mode demo "
            "(padrao: ring)."
        ),
    )

    parser.add_argument(
        "--delay",
        type=nonnegative_int,
        default=None,
        help=(
            "Atraso para demo ou figuras; "
            "no demo o padrao e 2 dias."
        ),
    )

    parser.add_argument(
        "--seed",
        type=nonnegative_int,
        default=42,
        help=(
            "Semente para --mode demo "
            "(padrao: 42)."
        ),
    )

    parser.add_argument(
        "--days",
        type=positive_int,
        default=60,
        help=(
            "Dias para --mode demo "
            "(padrao: 60)."
        ),
    )

    parser.add_argument(
        "--pattern",
        choices=(
            "frontier",
            "active",
        ),
        default="frontier",
        help=(
            "Padrao espacial nas figuras "
            "(padrao: frontier)."
        ),
    )

    parser.add_argument(
        "--figure-format",
        choices=(
            "png",
            "pdf",
            "both",
        ),
        default="both",
        help=(
            "Formato das figuras cientificas "
            "(padrao: both)."
        ),
    )

    return parser


def main() -> None:
    """Seleciona e executa o modo solicitado."""

    args = build_parser().parse_args()

    if args.mode == "demo":
        run_demo(args)

    elif args.mode == "smoke":
        run_smoke(args)

    elif args.mode == "experiments":
        run_full_experiments()

    elif args.mode == "figures":
        run_full_figures(args)

    elif args.mode == "all":
        run_full_experiments()
        run_full_figures(args)
        print("ALL OK!")

    else:
        raise ValueError(
            f"Modo desconhecido: {args.mode}"
        )


if __name__ == "__main__":
    main()
