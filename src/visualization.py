
"""Figuras reprodutiveis dos experimentos SEIR com vacinacao reativa.

Le resultados salvos por src.experiments, sem executar ou modificar simulacoes.
Os IC95 sao os que constam dos CSVs. Faixas sao limitadas a intervalos
fisicamente validos apenas na APRESENTACAO, sem alterar os dados originais.

Exemplos:
    python -m src.visualization --input-dir experiments/smoke_test
    python -m src.visualization --input-dir experiments --output-dir figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Permite salvar graficos sem abrir janelas.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"none": "#667085", "random": "#087EBC", "ring": "#D55E00"}

LABELS = {
    "none": "Sem vacinacao",
    "random": "Aleatoria",
    "ring": "Em anel",
}

STATES = {
    "S": ("Suscetiveis", "#6B7280"),
    "E": ("Expostos", "#D5A126"),
    "I": ("Infecciosos", "#D55E00"),
    "R": ("Recuperados", "#16876D"),
}

TABLE_FILES = {
    "daily": "summaries/daily_summary.csv",
    "scenarios": "summaries/scenario_summary.csv",
    "paired": "summaries/paired_strategies.csv",
    "spatial": "summaries/spatial_summary.csv",
}

NEEDED = {
    "daily": {
        "strategy", "detection_delay_days", "day",
        "metric", "mean", "ci95_low", "ci95_high",
    },
    "scenarios": {
        "strategy", "detection_delay_days", "metric",
        "mean", "ci95_low", "ci95_high",
    },
    "paired": {
        "detection_delay_days", "target", "reference",
        "metric", "mean_difference", "ci95_low", "ci95_high",
    },
    "spatial": {
        "strategy", "detection_delay_days", "day", "pattern",
        "n_total", "n_fit_ok", "mean_dimension",
        "ci95_low", "ci95_high",
    },
}


def load_tables(input_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Abre e confere os quatro arquivos de resumo necessarios."""

    folder = Path(input_dir)
    tables: dict[str, pd.DataFrame] = {}

    for name, relative in TABLE_FILES.items():
        filepath = folder / relative

        if not filepath.is_file():
            raise FileNotFoundError(
                f"Arquivo nao encontrado: {filepath}\n"
                "Execute antes: python -m src.experiments --mode smoke "
                "(ou --mode full)."
            )

        frame = pd.read_csv(filepath)
        missing = NEEDED[name] - set(frame.columns)

        if missing:
            raise ValueError(
                f"{filepath}: colunas ausentes: {sorted(missing)}"
            )

        if frame.empty:
            raise ValueError(f"{filepath}: tabela vazia.")

        tables[name] = frame

    return tables


def configure_style() -> None:
    """Estilo neutro, legivel em artigo e apresentacao."""

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.16,
        "lines.linewidth": 2.1,
        "savefig.dpi": 250,
        "pdf.fonttype": 42,
    })


def _series(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    x_col: str,
    mean_col: str,
    label: str,
    color: str,
    multiplier: float = 1.0,
    minimum: float | None = None,
    maximum: float | None = None,
) -> bool:
    """Desenha media e IC95; ignora faixas indefinidas."""

    if frame.empty:
        return False

    ordered = frame.sort_values(x_col)

    x = pd.to_numeric(
        ordered[x_col], errors="coerce"
    ).to_numpy(dtype=float)

    mean = pd.to_numeric(
        ordered[mean_col], errors="coerce"
    ).to_numpy(dtype=float) * multiplier

    low = pd.to_numeric(
        ordered["ci95_low"], errors="coerce"
    ).to_numpy(dtype=float) * multiplier

    high = pd.to_numeric(
        ordered["ci95_high"], errors="coerce"
    ).to_numpy(dtype=float) * multiplier

    if minimum is not None:
        low = np.maximum(low, minimum)

    if maximum is not None:
        high = np.minimum(high, maximum)

    valid_mean = np.isfinite(x) & np.isfinite(mean)

    if not valid_mean.any():
        return False

    ax.plot(
        x,
        mean,
        color=color,
        marker="o" if len(x) <= 12 else None,
        markersize=4,
        label=label,
    )

    valid_ci = (
        valid_mean
        & np.isfinite(low)
        & np.isfinite(high)
        & (low <= high)
    )

    if valid_ci.any():
        ax.fill_between(
            x,
            low,
            high,
            where=valid_ci,
            color=color,
            alpha=0.15,
        )

    return True


def _legend(ax: plt.Axes) -> None:
    """Adiciona legenda somente quando existem curvas."""

    handles, _ = ax.get_legend_handles_labels()

    if handles:
        ax.legend(frameon=False, fontsize=9)


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    formats: tuple[str, ...],
    smoke: bool,
) -> list[Path]:
    """Exporta figuras e identifica resultados de teste."""

    if smoke:
        fig.text(
            0.5,
            0.008,
            "TESTE TECNICO - NAO UTILIZAR COMO RESULTADO FINAL",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#B42318",
        )

        fig.subplots_adjust(bottom=0.13)

    else:
        fig.subplots_adjust(bottom=0.12)

    created = []

    for ext in formats:
        target = output_dir / f"{filename}.{ext}"

        fig.savefig(
            target,
            bbox_inches="tight",
            dpi=250,
        )

        created.append(target)

    plt.close(fig)

    return created


def plot_seir(
    daily: pd.DataFrame,
    delay: int,
) -> plt.Figure:
    """Quatro compartimentos para vacinacao em anel."""

    subset = daily.loc[
        (daily.strategy == "ring")
        & (daily.detection_delay_days == delay)
    ]

    if subset.empty:
        raise ValueError(
            f"Sem trajetorias para anel e atraso={delay}."
        )

    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 7), sharex=True
    )

    initial = subset.loc[
        (subset.day == 0)
        & (subset.metric.isin(STATES))
    ]

    population = (
        float(initial["mean"].sum())
        if len(initial) == 4
        else None
    )

    for ax, (state, (label, color)) in zip(
        axes.flat,
        STATES.items(),
    ):
        data = subset.loc[subset.metric == state]

        _series(
            ax,
            data,
            x_col="day",
            mean_col="mean",
            label=label,
            color=color,
            minimum=0,
            maximum=population,
        )

        ax.set_title(
            label,
            loc="left",
            fontweight="bold",
        )

        ax.set_ylabel("Individuos")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Dia simulado")

    fig.suptitle(
        f"Evolucao SEIR - vacinacao em anel, atraso {delay} dias",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0.025, 1, 0.95))

    return fig


def plot_infectious(
    daily: pd.DataFrame,
    delay: int,
) -> plt.Figure:
    """Compara infecciosos ao longo do tempo."""

    fig, ax = plt.subplots(figsize=(9, 5.2))

    found = False

    for strategy in ("none", "random", "ring"):
        sub = daily.loc[
            (daily.strategy == strategy)
            & (daily.detection_delay_days == delay)
            & (daily.metric == "I")
        ]

        found |= _series(
            ax,
            sub,
            x_col="day",
            mean_col="mean",
            label=LABELS[strategy],
            color=COLORS[strategy],
            minimum=0,
        )

    if not found:
        raise ValueError(
            "Nao ha trajetorias de infecciosos para este atraso."
        )

    ax.set(
        title=f"Infecciosos no tempo - atraso de deteccao: {delay} dias",
        xlabel="Dia simulado",
        ylabel="Individuos infecciosos",
    )

    ax.set_ylim(bottom=0)

    _legend(ax)
    fig.tight_layout()

    return fig


def plot_attack_rate(
    scenarios: pd.DataFrame,
) -> plt.Figure:
    """Taxa de ataque (%) segundo estrategia e atraso."""

    fig, ax = plt.subplots(figsize=(9, 5.2))

    found = False

    for strategy in ("none", "random", "ring"):
        sub = scenarios.loc[
            (scenarios.strategy == strategy)
            & (scenarios.metric == "attack_rate")
        ]

        found |= _series(
            ax,
            sub,
            x_col="detection_delay_days",
            mean_col="mean",
            label=LABELS[strategy],
            color=COLORS[strategy],
            multiplier=100,
            minimum=0,
            maximum=100,
        )

    if not found:
        raise ValueError(
            "Nao existem dados da metrica attack_rate."
        )

    ax.set(
        title="Taxa de ataque por atraso na deteccao",
        xlabel="Atraso na deteccao (dias)",
        ylabel="Populacao infectada (%)",
    )

    ax.set_ylim(0, 105)

    _legend(ax)
    fig.tight_layout()

    return fig


def plot_paired(
    paired: pd.DataFrame,
) -> plt.Figure:
    """Diferenca pareada de infeccoes: anel menos aleatoria."""

    sub = paired.loc[
        (paired.metric == "cumulative_infections")
        & (paired.target == "ring")
        & (paired.reference == "random")
    ]

    if sub.empty:
        raise ValueError(
            "Nao ha comparacao pareada ring - random."
        )

    fig, ax = plt.subplots(figsize=(9, 5.2))

    _series(
        ax,
        sub,
        x_col="detection_delay_days",
        mean_col="mean_difference",
        label="Anel - aleatoria",
        color=COLORS["ring"],
    )

    ax.axhline(
        0,
        color="#343A40",
        linestyle="--",
        linewidth=1.2,
    )

    ax.set(
        title="Diferenca pareada de infeccoes acumuladas",
        xlabel="Atraso na deteccao (dias)",
        ylabel="Diferenca (individuos; anel - aleatoria)",
    )

    ax.text(
        0.02,
        0.02,
        "Valores negativos favorecem anel em numero de infeccoes.\n"
        "O numero de doses efetivamente utilizadas pode diferir.",
        transform=ax.transAxes,
        va="bottom",
        fontsize=8,
        color="#475467",
    )

    _legend(ax)
    fig.tight_layout()

    return fig


def plot_doses(
    scenarios: pd.DataFrame,
) -> plt.Figure:
    """Compara doses efetivamente administradas."""

    fig, ax = plt.subplots(figsize=(9, 5.2))

    found = False

    for strategy in ("none", "random", "ring"):
        sub = scenarios.loc[
            (scenarios.strategy == strategy)
            & (scenarios.metric == "doses_administered")
        ]

        found |= _series(
            ax,
            sub,
            x_col="detection_delay_days",
            mean_col="mean",
            label=LABELS[strategy],
            color=COLORS[strategy],
            minimum=0,
        )

    if not found:
        raise ValueError(
            "Nao existem dados da metrica doses_administered."
        )

    ax.set(
        title="Doses administradas por atraso na deteccao",
        xlabel="Atraso na deteccao (dias)",
        ylabel="Doses efetivamente aplicadas",
    )

    ax.set_ylim(bottom=0)

    _legend(ax)
    fig.tight_layout()

    return fig


def plot_dimension(
    spatial: pd.DataFrame,
    delay: int,
    pattern: str,
) -> plt.Figure:
    """Dimensao box-counting onde o ajuste foi aceito."""

    fig, ax = plt.subplots(figsize=(9, 5.2))

    found = False

    for strategy in ("none", "random", "ring"):
        sub = spatial.loc[
            (spatial.strategy == strategy)
            & (spatial.detection_delay_days == delay)
            & (spatial.pattern == pattern)
            & (spatial.n_fit_ok > 0)
        ]

        found |= _series(
            ax,
            sub,
            x_col="day",
            mean_col="mean_dimension",
            label=LABELS[strategy],
            color=COLORS[strategy],
            minimum=0,
            maximum=2,
        )

    if not found:
        ax.text(
            0.5,
            0.5,
            "Nenhuma estimativa espacial aceita neste cenario.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#667085",
        )

    ax.set(
        title=f"Dimensao box-counting - {pattern}, atraso {delay} dias",
        xlabel="Dia simulado",
        ylabel="Dimensao estimada (escala finita)",
    )

    ax.set_ylim(0, 2.1)

    pattern_days = spatial.loc[
        (spatial.detection_delay_days == delay)
        & (spatial.pattern == pattern),
        "day",
    ]

    if not pattern_days.empty:
        ax.set_xlim(
            0,
            max(1, int(pattern_days.max())),
        )

    ax.text(
        0.01,
        -0.18,
        "A estimativa em grade finita nao demonstra fractalidade. "
        "Apenas ajustes com fit_status='ok' entram na media.",
        transform=ax.transAxes,
        fontsize=8,
        color="#475467",
    )

    _legend(ax)
    fig.tight_layout()

    return fig


def plot_fit_quality(
    spatial: pd.DataFrame,
    delay: int,
    pattern: str,
) -> plt.Figure:
    """Fracao de replicas com ajuste espacial aceito."""

    fig, ax = plt.subplots(figsize=(9, 5.2))

    found = False

    for strategy in ("none", "random", "ring"):
        sub = spatial.loc[
            (spatial.strategy == strategy)
            & (spatial.detection_delay_days == delay)
            & (spatial.pattern == pattern)
        ].sort_values("day")

        if sub.empty:
            continue

        x = sub["day"].to_numpy(dtype=float)

        valid = (
            sub["n_total"].to_numpy(dtype=float) > 0
        )

        percentage = np.full(
            len(sub),
            np.nan,
            dtype=float,
        )

        percentage[valid] = (
            100
            * sub.loc[
                valid, "n_fit_ok"
            ].to_numpy(dtype=float)
            / sub.loc[
                valid, "n_total"
            ].to_numpy(dtype=float)
        )

        ax.plot(
            x,
            percentage,
            marker="o",
            markersize=4,
            label=LABELS[strategy],
            color=COLORS[strategy],
        )

        found = True

    if not found:
        raise ValueError(
            "Nao existem medidas espaciais para este cenario."
        )

    ax.set(
        title=f"Qualidade da estimativa box-counting - {pattern}",
        xlabel="Dia simulado",
        ylabel="Replicas com ajuste aceito (%)",
    )

    ax.set_ylim(-3, 103)

    _legend(ax)
    fig.tight_layout()

    return fig


def generate_figures(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    delay: int | None = None,
    pattern: str = "frontier",
    file_format: str = "both",
) -> list[Path]:
    """Gera todas as figuras a partir dos CSVs existentes."""

    if pattern not in ("frontier", "active"):
        raise ValueError(
            "pattern deve ser 'frontier' ou 'active'."
        )

    if file_format not in ("png", "pdf", "both"):
        raise ValueError(
            "file_format deve ser png, pdf ou both."
        )

    tables = load_tables(input_dir)

    known_delays = sorted(
        tables["daily"]["detection_delay_days"].unique()
    )

    if delay is None:
        delay = (
            2 if 2 in known_delays
            else int(known_delays[0])
        )

    if delay not in known_delays:
        raise ValueError(
            f"Atraso {delay} indisponivel. "
            f"Opcoes: {known_delays}"
        )

    output = Path(output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    smoke = (
        "smoke" in str(Path(input_dir)).lower()
    )

    formats = (
        ("png", "pdf")
        if file_format == "both"
        else (file_format,)
    )

    configure_style()

    plans = (
        (
            "01_curvas_seir",
            lambda: plot_seir(
                tables["daily"], delay
            ),
        ),
        (
            "02_infecciosos_estrategias",
            lambda: plot_infectious(
                tables["daily"], delay
            ),
        ),
        (
            "03_taxa_ataque_atrasos",
            lambda: plot_attack_rate(
                tables["scenarios"]
            ),
        ),
        (
            "04_diferenca_pareada",
            lambda: plot_paired(
                tables["paired"]
            ),
        ),
        (
            "05_doses_administradas",
            lambda: plot_doses(
                tables["scenarios"]
            ),
        ),
        (
            "06_dimensao_boxcounting",
            lambda: plot_dimension(
                tables["spatial"],
                delay,
                pattern,
            ),
        ),
        (
            "07_qualidade_boxcounting",
            lambda: plot_fit_quality(
                tables["spatial"],
                delay,
                pattern,
            ),
        ),
    )

    created: list[Path] = []

    for filename, builder in plans:
        figure = builder()

        created.extend(
            _save(
                figure,
                output,
                filename,
                formats,
                smoke,
            )
        )

        print(
            f"Figura gerada: {filename}"
        )

    return created


def main() -> None:
    """Interface de linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Gera graficos a partir "
            "de experimentos SEIR."
        )
    )

    parser.add_argument(
        "--input-dir",
        default="experiments/smoke_test",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
    )

    parser.add_argument(
        "--delay",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--pattern",
        choices=("frontier", "active"),
        default="frontier",
    )

    parser.add_argument(
        "--format",
        choices=("png", "pdf", "both"),
        default="both",
    )

    args = parser.parse_args()

    out = args.output_dir

    if out is None:
        out = (
            "figures/smoke_test"
            if "smoke" in args.input_dir.lower()
            else "figures"
        )

    paths = generate_figures(
        args.input_dir,
        out,
        delay=args.delay,
        pattern=args.pattern,
        file_format=args.format,
    )

    print(
        f"Total de arquivos: {len(paths)}"
    )

    print(
        f"Diretorio: {Path(out).resolve()}"
    )

    print("VISUALIZATION OK!")


if __name__ == "__main__":
    main()
