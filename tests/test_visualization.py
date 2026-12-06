
"""Testes da exportacao de figuras SEIR a partir dos resumos Monte Carlo.

Executar na raiz do projeto:
    python -m pytest tests/test_visualization.py -v

As tabelas sao artificiais e pequenas. Nenhuma simulacao epidemiologica
sera executada e nenhum resultado deste arquivo deve entrar no artigo.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.visualization import (
    COLORS,
    LABELS,
    TABLE_FILES,
    _save,
    configure_style,
    generate_figures,
    load_tables,
    main,
    plot_attack_rate,
    plot_dimension,
    plot_doses,
    plot_fit_quality,
    plot_infectious,
    plot_paired,
    plot_seir,
)


STRATEGIES = ("none", "random", "ring")
DELAYS = (0, 5)
DAYS = tuple(range(9))
SNAPSHOT_DAYS = (0, 2, 5, 8)
PATTERNS = ("frontier", "active")

FIGURE_STEMS = (
    "01_curvas_seir",
    "02_infecciosos_estrategias",
    "03_taxa_ataque_atrasos",
    "04_diferenca_pareada",
    "05_doses_administradas",
    "06_dimensao_boxcounting",
    "07_qualidade_boxcounting",
)


@pytest.fixture(autouse=True)
def close_figures_after_test():
    """Nao deixar figuras abertas entre testes."""
    yield
    plt.close("all")


def _synthetic_tables() -> dict[str, pd.DataFrame]:
    """Construcao independente dos quatro resumos usados pelos graficos."""

    daily_rows = []
    scenario_rows = []
    paired_rows = []
    spatial_rows = []

    for strategy in STRATEGIES:

        for delay in DELAYS:

            for day in DAYS:

                multiplier = {
                    "none": 3,
                    "random": 2,
                    "ring": 1,
                }[strategy]

                exposed = multiplier * min(day, 3)
                infectious = 1 + multiplier * min(day, 5)
                recovered = multiplier * max(0, day - 3)

                susceptible = (
                    100 - exposed - infectious - recovered
                )

                values = {
                    "S": susceptible,
                    "E": exposed,
                    "I": infectious,
                    "R": recovered,
                    "new_exposures": (
                        multiplier if day > 0 else 0
                    ),
                    "new_detections": (
                        1 if day >= delay and day > 0 else 0
                    ),
                    "cumulative_infections": (
                        100 - susceptible
                    ),
                    "cumulative_doses": (
                        0
                        if strategy == "none"
                        else day * (
                            2 if strategy == "random" else 1
                        )
                    ),
                }

                for metric, mean in values.items():

                    daily_rows.append({
                        "strategy": strategy,
                        "detection_delay_days": delay,
                        "day": day,
                        "metric": metric,
                        "n": 3,
                        "mean": float(mean),
                        "ci95_low": float(mean - 2),
                        "ci95_high": float(mean + 2),
                    })

            attack = {
                "none": 0.32,
                "random": 0.22,
                "ring": 0.15,
            }[strategy]

            doses = {
                "none": 0,
                "random": 35,
                "ring": 20,
            }[strategy]

            for metric, mean, spread in (
                (
                    "attack_rate",
                    attack + 0.01 * (delay / 5),
                    0.03,
                ),
                (
                    "cumulative_infections",
                    100 * attack,
                    4,
                ),
                (
                    "doses_administered",
                    doses,
                    3,
                ),
            ):

                scenario_rows.append({
                    "strategy": strategy,
                    "detection_delay_days": delay,
                    "metric": metric,
                    "n_total": 3,
                    "n": 3,
                    "mean": float(mean),
                    "ci95_low": float(mean - spread),
                    "ci95_high": float(mean + spread),
                })

            for day in SNAPSHOT_DAYS:

                for pattern in PATTERNS:

                    n_ok = (
                        0
                        if day == 0
                        else (
                            1 if day == 2 else 3
                        )
                    )

                    if (
                        strategy == "ring"
                        and pattern == "frontier"
                        and day == 8
                    ):
                        n_ok = 0

                    mean_dim = (
                        np.nan
                        if n_ok == 0
                        else 1.15 + 0.05 * (day / 2)
                    )

                    spatial_rows.append({
                        "strategy": strategy,
                        "detection_delay_days": delay,
                        "day": day,
                        "pattern": pattern,
                        "n_total": 3,
                        "n_fit_ok": n_ok,
                        "n_discarded": 3 - n_ok,
                        "mean_dimension": mean_dim,
                        "ci95_low": (
                            np.nan
                            if n_ok == 0
                            else mean_dim - 0.08
                        ),
                        "ci95_high": (
                            np.nan
                            if n_ok == 0
                            else mean_dim + 0.08
                        ),
                    })

    for delay in DELAYS:

        for metric, mean in (
            (
                "cumulative_infections",
                -7 if delay == 0 else -3,
            ),
            (
                "doses_administered",
                -15,
            ),
        ):

            paired_rows.append({
                "detection_delay_days": delay,
                "target": "ring",
                "reference": "random",
                "metric": metric,
                "n_total_pairs": 3,
                "n_valid_pairs": 3,
                "mean_difference": float(mean),
                "ci95_low": float(mean - 2),
                "ci95_high": float(mean + 2),
            })

    return {
        "daily": pd.DataFrame(daily_rows),
        "scenarios": pd.DataFrame(scenario_rows),
        "paired": pd.DataFrame(paired_rows),
        "spatial": pd.DataFrame(spatial_rows),
    }


def _write_tables(
    root: Path,
    tables: dict[str, pd.DataFrame],
) -> None:
    """Salva os resumos sinteticos em um diretorio temporario."""

    for key, filename in TABLE_FILES.items():

        filepath = root / filename

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        tables[key].to_csv(
            filepath,
            index=False,
        )


@pytest.fixture(scope="module")
def source_files(tmp_path_factory):
    """Prepara arquivos sinteticos reutilizaveis pelos testes."""

    root = (
        tmp_path_factory.mktemp("seir_visual_sources")
        / "synthetic_data"
    )

    tables = _synthetic_tables()

    _write_tables(
        root,
        tables,
    )

    return root, tables


@pytest.fixture(scope="module")
def png_figures(source_files, tmp_path_factory):
    """Exporta as sete figuras PNG uma unica vez."""

    root, _ = source_files

    dest = (
        tmp_path_factory.mktemp("seir_visual_png")
        / "figures"
    )

    paths = generate_figures(
        root,
        dest,
        delay=5,
        pattern="frontier",
        file_format="png",
    )

    return dest, paths


# ============================================================
# 1. LEITURA DOS CSVs E VALIDACAO DE DADOS
# ============================================================

def test_load_tables_returns_four_named_dataframes(
    source_files,
):
    root, tables = source_files

    loaded = load_tables(root)

    assert set(loaded) == set(TABLE_FILES)

    for key in TABLE_FILES:

        assert isinstance(
            loaded[key],
            pd.DataFrame,
        )

        assert len(
            loaded[key]
        ) == len(tables[key])


def test_load_tables_does_not_change_csv_files(
    source_files,
):
    root, _ = source_files

    before = {
        name: hashlib.sha256(
            (root / relative).read_bytes()
        ).digest()
        for name, relative in TABLE_FILES.items()
    }

    load_tables(root)

    after = {
        name: hashlib.sha256(
            (root / relative).read_bytes()
        ).digest()
        for name, relative in TABLE_FILES.items()
    }

    assert before == after


def test_missing_input_directory_is_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_tables(
            tmp_path / "does_not_exist"
        )


@pytest.mark.parametrize(
    "missing_table",
    tuple(TABLE_FILES),
)
def test_missing_required_summary_file_is_rejected(
    tmp_path,
    missing_table,
):

    folder = tmp_path / "synthetic_dataset"

    _write_tables(
        folder,
        _synthetic_tables(),
    )

    (
        folder / TABLE_FILES[missing_table]
    ).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Arquivo nao encontrado",
    ):

        load_tables(folder)


@pytest.mark.parametrize(
    "corrupt_table",
    tuple(TABLE_FILES),
)
def test_missing_required_column_is_rejected(
    tmp_path,
    corrupt_table,
):

    data = _synthetic_tables()

    data[corrupt_table] = data[
        corrupt_table
    ].drop(
        columns=(
            "strategy"
            if corrupt_table != "paired"
            else "target"
        )
    )

    folder = tmp_path / "synthetic_dataset"

    _write_tables(
        folder,
        data,
    )

    with pytest.raises(
        ValueError,
        match="colunas ausentes",
    ):

        load_tables(folder)


@pytest.mark.parametrize(
    "empty_table",
    tuple(TABLE_FILES),
)
def test_summary_with_header_but_no_records_is_rejected(
    tmp_path,
    empty_table,
):

    data = _synthetic_tables()

    data[empty_table] = (
        data[empty_table].iloc[:0]
    )

    folder = tmp_path / "synthetic_dataset"

    _write_tables(
        folder,
        data,
    )

    with pytest.raises(
        ValueError,
        match="tabela vazia",
    ):

        load_tables(folder)


# ============================================================
# 2. FIGURAS INDIVIDUAIS E INTEGRIDADE DOS VALORES
# ============================================================

def test_configure_style_uses_readable_font_and_hides_top_spine():

    with plt.rc_context():

        configure_style()

        assert plt.rcParams["font.family"] == [
            "DejaVu Sans"
        ]

        assert (
            plt.rcParams["axes.spines.top"]
            is False
        )

        assert (
            plt.rcParams["savefig.dpi"]
            == 250
        )


def test_colors_and_strategy_labels_cover_all_strategies():

    assert set(STRATEGIES).issubset(
        COLORS
    )

    assert set(STRATEGIES).issubset(
        LABELS
    )

    assert len({
        COLORS[s]
        for s in STRATEGIES
    }) == 3


def test_seir_figure_has_four_compartments(
    source_files,
):

    _, tables = source_files

    fig = plot_seir(
        tables["daily"],
        delay=5,
    )

    assert len(fig.axes) == 4

    for ax in fig.axes:

        assert len(ax.lines) == 1

        assert ax.get_ylabel() == (
            "Individuos"
        )

        assert ax.get_xlabel() == (
            "Dia simulado"
        )


def test_seir_figure_uses_ring_data_not_random_data(
    source_files,
):

    _, tables = source_files

    fig = plot_seir(
        tables["daily"],
        delay=5,
    )

    expected = tables["daily"].loc[
        (
            tables["daily"].strategy
            == "ring"
        )
        & (
            tables["daily"].detection_delay_days
            == 5
        )
        & (
            tables["daily"].metric
            == "S"
        )
    ].sort_values("day")

    np.testing.assert_allclose(
        fig.axes[0].lines[0].get_ydata(),
        expected["mean"],
    )


def test_seir_plot_rejects_unavailable_detection_delay(
    source_files,
):

    _, tables = source_files

    with pytest.raises(
        ValueError,
        match="Sem trajetorias",
    ):

        plot_seir(
            tables["daily"],
            delay=99,
        )


def test_infectious_plot_has_a_curve_for_each_strategy(
    source_files,
):

    _, tables = source_files

    fig = plot_infectious(
        tables["daily"],
        delay=5,
    )

    ax = fig.axes[0]

    assert len(ax.lines) == 3

    assert {
        line.get_label()
        for line in ax.lines
    } == set(LABELS.values())

    assert len(ax.collections) == 3


def test_infectious_plot_rejects_absent_delay(
    source_files,
):

    _, tables = source_files

    with pytest.raises(
        ValueError,
        match="Nao ha trajetorias",
    ):

        plot_infectious(
            tables["daily"],
            delay=99,
        )


def test_attack_rate_is_plotted_as_percentage_not_fraction(
    source_files,
):

    _, tables = source_files

    fig = plot_attack_rate(
        tables["scenarios"]
    )

    ax = fig.axes[0]

    assert len(ax.lines) == 3

    ring = next(
        line
        for line in ax.lines
        if line.get_label() == LABELS["ring"]
    )

    np.testing.assert_allclose(
        ring.get_ydata(),
        [15, 16],
    )

    assert ax.get_ylim()[0] == 0


def test_attack_rate_figure_rejects_missing_metric(
    source_files,
):

    _, tables = source_files

    data = tables["scenarios"].loc[
        tables["scenarios"].metric
        != "attack_rate"
    ]

    with pytest.raises(
        ValueError,
        match="attack_rate",
    ):

        plot_attack_rate(data)


def test_paired_plot_shows_correct_difference_and_zero_reference(
    source_files,
):

    _, tables = source_files

    fig = plot_paired(
        tables["paired"]
    )

    ax = fig.axes[0]

    data_line = next(
        line
        for line in ax.lines
        if line.get_label() == (
            "Anel - aleatoria"
        )
    )

    np.testing.assert_allclose(
        data_line.get_xdata(),
        [0, 5],
    )

    np.testing.assert_allclose(
        data_line.get_ydata(),
        [-7, -3],
    )

    assert any(
        np.all(
            np.asarray(
                line.get_ydata(),
                dtype=float,
            ) == 0
        )
        for line in ax.lines
    )


def test_paired_plot_rejects_absent_comparison(
    source_files,
):

    _, tables = source_files

    data = tables["paired"].copy()

    data["target"] = "none"

    with pytest.raises(
        ValueError,
        match="Nao ha comparacao pareada",
    ):

        plot_paired(data)


def test_doses_plot_displays_applied_doses_not_budget(
    source_files,
):

    _, tables = source_files

    fig = plot_doses(
        tables["scenarios"]
    )

    lines = {
        line.get_label(): line
        for line in fig.axes[0].lines
    }

    np.testing.assert_allclose(
        lines[LABELS["none"]].get_ydata(),
        [0, 0],
    )

    np.testing.assert_allclose(
        lines[LABELS["random"]].get_ydata(),
        [35, 35],
    )

    np.testing.assert_allclose(
        lines[LABELS["ring"]].get_ydata(),
        [20, 20],
    )


def test_doses_plot_rejects_missing_metric(
    source_files,
):

    _, tables = source_files

    data = tables["scenarios"].loc[
        tables["scenarios"].metric
        != "doses_administered"
    ]

    with pytest.raises(
        ValueError,
        match="doses_administered",
    ):

        plot_doses(data)


def test_dimension_plot_uses_only_days_with_accepted_fits(
    source_files,
):

    _, tables = source_files

    fig = plot_dimension(
        tables["spatial"],
        delay=5,
        pattern="frontier",
    )

    lines = {
        line.get_label(): line
        for line in fig.axes[0].lines
    }

    assert len(lines) == 3

    np.testing.assert_allclose(
        lines[LABELS["ring"]].get_xdata(),
        [2, 5],
    )

    assert fig.axes[0].get_ylim()[0] == 0

    assert fig.axes[0].get_ylim()[1] >= 2


def test_dimension_plot_handles_no_valid_fits_without_fabricating_values(
    source_files,
):

    _, tables = source_files

    no_fits = tables["spatial"].copy()

    no_fits["n_fit_ok"] = 0

    no_fits["mean_dimension"] = np.nan

    fig = plot_dimension(
        no_fits,
        delay=5,
        pattern="frontier",
    )

    assert len(
        fig.axes[0].lines
    ) == 0

    assert any(
        "Nenhuma estimativa" in text.get_text()
        for text in fig.axes[0].texts
    )


def test_fit_quality_plots_fraction_of_accepted_replicates_as_percentage(
    source_files,
):

    _, tables = source_files

    fig = plot_fit_quality(
        tables["spatial"],
        delay=5,
        pattern="frontier",
    )

    lines = {
        line.get_label(): line
        for line in fig.axes[0].lines
    }

    assert len(lines) == 3

    np.testing.assert_allclose(
        lines[LABELS["ring"]].get_ydata(),
        [0, 100 / 3, 100, 0],
    )

    assert fig.axes[0].get_ylim()[1] >= 100


def test_fit_quality_handles_zero_denominator_with_nan(
    source_files,
):

    _, tables = source_files

    spatial = tables["spatial"].copy()

    spatial.loc[
        (
            spatial.strategy == "ring"
        )
        & (
            spatial.day == 2
        ),
        "n_total",
    ] = 0

    fig = plot_fit_quality(
        spatial,
        delay=5,
        pattern="frontier",
    )

    ring = next(
        line
        for line in fig.axes[0].lines
        if line.get_label() == LABELS["ring"]
    )

    assert np.isnan(
        np.asarray(
            ring.get_ydata(),
            dtype=float,
        )[1]
    )


def test_fit_quality_rejects_absent_pattern(
    source_files,
):

    _, tables = source_files

    with pytest.raises(
        ValueError,
        match="Nao existem medidas espaciais",
    ):

        plot_fit_quality(
            tables["spatial"],
            delay=5,
            pattern="unknown",
        )


def test_missing_confidence_intervals_do_not_prevent_plotting(
    source_files,
):

    _, tables = source_files

    daily = tables["daily"].copy()

    daily[
        [
            "ci95_low",
            "ci95_high",
        ]
    ] = np.nan

    fig = plot_infectious(
        daily,
        delay=5,
    )

    assert len(fig.axes[0].lines) == 3

    assert len(
        fig.axes[0].collections
    ) == 0


def test_plotting_does_not_mutate_input_dataframe(
    source_files,
):

    _, tables = source_files

    before = {
        key: frame.copy(deep=True)
        for key, frame in tables.items()
    }

    plot_seir(
        tables["daily"],
        5,
    )

    plot_infectious(
        tables["daily"],
        5,
    )

    plot_attack_rate(
        tables["scenarios"]
    )

    plot_paired(
        tables["paired"]
    )

    plot_doses(
        tables["scenarios"]
    )

    plot_dimension(
        tables["spatial"],
        5,
        "frontier",
    )

    plot_fit_quality(
        tables["spatial"],
        5,
        "frontier",
    )

    for key in tables:

        pd.testing.assert_frame_equal(
            tables[key],
            before[key],
        )


# ============================================================
# 3. EXPORTACAO, FORMATO DOS ARQUIVOS E MARCACAO DE TESTE
# ============================================================

def test_png_export_creates_exactly_seven_expected_files(
    png_figures,
):

    folder, paths = png_figures

    assert len(paths) == 7

    assert {
        p.stem
        for p in paths
    } == set(FIGURE_STEMS)

    assert all(
        p.parent == folder
        for p in paths
    )

    assert all(
        p.suffix == ".png" and p.is_file()
        for p in paths
    )


def test_png_files_have_valid_signatures_and_nontrivial_size(
    png_figures,
):

    _, paths = png_figures

    assert all(
        p.read_bytes().startswith(
            b"\x89PNG\r\n\x1a\n"
        )
        for p in paths
    )

    assert all(
        p.stat().st_size > 1000
        for p in paths
    )


def test_pdf_export_creates_seven_vector_documents(
    source_files,
    tmp_path,
):

    root, _ = source_files

    paths = generate_figures(
        root,
        tmp_path / "figures",
        file_format="pdf",
        delay=5,
    )

    assert len(paths) == 7

    assert {
        p.stem
        for p in paths
    } == set(FIGURE_STEMS)

    assert all(
        p.read_bytes().startswith(
            b"%PDF-"
        )
        for p in paths
    )


def test_both_formats_create_fourteen_files(
    source_files,
    tmp_path,
):

    root, _ = source_files

    paths = generate_figures(
        root,
        tmp_path / "figures",
        file_format="both",
        delay=5,
    )

    assert len(paths) == 14

    assert {
        p.stem
        for p in paths
    } == set(FIGURE_STEMS)

    assert {
        p.suffix
        for p in paths
    } == {
        ".png",
        ".pdf",
    }


def test_figure_export_leaves_no_open_figures(
    source_files,
    tmp_path,
):

    root, _ = source_files

    before = set(
        plt.get_fignums()
    )

    generate_figures(
        root,
        tmp_path / "figures",
        file_format="png",
        delay=5,
    )

    assert set(
        plt.get_fignums()
    ) == before


def test_save_marks_smoke_figures_visibly(
    tmp_path,
):

    fig, ax = plt.subplots()

    ax.plot(
        [0, 1],
        [1, 2],
    )

    paths = _save(
        fig,
        tmp_path,
        "smoke_marker",
        ("png",),
        smoke=True,
    )

    assert len(paths) == 1

    assert paths[0].is_file()

    assert any(
        "TESTE TECNICO" in text.get_text()
        for text in fig.texts
    )


def test_save_does_not_mark_final_figures_as_smoke(
    tmp_path,
):

    fig, ax = plt.subplots()

    ax.plot(
        [0, 1],
        [1, 2],
    )

    paths = _save(
        fig,
        tmp_path,
        "no_smoke_marker",
        ("pdf",),
        smoke=False,
    )

    assert len(paths) == 1

    assert paths[0].is_file()

    assert not any(
        "TESTE TECNICO" in text.get_text()
        for text in fig.texts
    )


def test_generation_does_not_modify_source_csvs(
    source_files,
    tmp_path,
):

    root, _ = source_files

    before = {
        key: (
            root / relative
        ).read_bytes()
        for key, relative in TABLE_FILES.items()
    }

    generate_figures(
        root,
        tmp_path / "figures",
        file_format="png",
        delay=5,
    )

    for key, relative in TABLE_FILES.items():

        assert (
            root / relative
        ).read_bytes() == before[key]


def test_generated_figures_support_active_spatial_pattern(
    source_files,
    tmp_path,
):

    root, _ = source_files

    paths = generate_figures(
        root,
        tmp_path / "figures",
        delay=0,
        pattern="active",
        file_format="png",
    )

    assert len(paths) == 7

    assert all(
        p.is_file()
        for p in paths
    )


# ============================================================
# 4. ARGUMENTOS INVALIDOS E INTERFACE DE LINHA DE COMANDO
# ============================================================

@pytest.mark.parametrize(
    "bad_pattern",
    [
        "unknown",
        "infectious",
        "",
    ],
)
def test_generate_figures_rejects_invalid_spatial_pattern(
    source_files,
    tmp_path,
    bad_pattern,
):

    root, _ = source_files

    with pytest.raises(
        ValueError,
        match="pattern deve ser",
    ):

        generate_figures(
            root,
            tmp_path / "figures",
            pattern=bad_pattern,
        )


@pytest.mark.parametrize(
    "bad_format",
    [
        "jpg",
        "svg",
        "",
        "PNG",
    ],
)
def test_generate_figures_rejects_invalid_file_format(
    source_files,
    tmp_path,
    bad_format,
):

    root, _ = source_files

    with pytest.raises(
        ValueError,
        match="file_format deve ser",
    ):

        generate_figures(
            root,
            tmp_path / "figures",
            file_format=bad_format,
        )


def test_generate_figures_rejects_unavailable_delay(
    source_files,
    tmp_path,
):

    root, _ = source_files

    with pytest.raises(
        ValueError,
        match="Atraso 99 indisponivel",
    ):

        generate_figures(
            root,
            tmp_path / "figures",
            delay=99,
        )


def test_generate_figures_selects_first_delay_when_two_is_absent(
    source_files,
    tmp_path,
):

    root, _ = source_files

    paths = generate_figures(
        root,
        tmp_path / "figures",
        delay=None,
        file_format="png",
    )

    assert len(paths) == 7

    assert all(
        p.is_file()
        for p in paths
    )


def test_cli_generates_figures_with_explicit_arguments(
    source_files,
    tmp_path,
    monkeypatch,
    capsys,
):

    root, _ = source_files

    out = tmp_path / "cli_figures"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.visualization",
            "--input-dir",
            str(root),
            "--output-dir",
            str(out),
            "--delay",
            "5",
            "--pattern",
            "active",
            "--format",
            "png",
        ],
    )

    main()

    output = capsys.readouterr().out

    assert "VISUALIZATION OK!" in output

    assert "Total de arquivos: 7" in output

    assert len(
        list(out.glob("*.png"))
    ) == 7
