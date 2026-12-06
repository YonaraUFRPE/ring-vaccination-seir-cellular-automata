
"""Testes do orquestrador de experimentos Monte Carlo SEIR.

Execute na raiz do repositorio:
    python -m pytest tests/test_experiments.py -v

Usa um plano pequeno (12 simulacoes), sem executar as 360 replicas
experimentais e sem gerar evidencias clinicas.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    ExperimentConfig,
    GridConfig,
    SimulationConfig,
    VaccinationStrategy,
)
from src.experiments import (
    DAILY_METRICS,
    SPATIAL_PATTERNS,
    ExperimentResults,
    _default_snapshot_days,
    run_experiments,
)
from src.statistics import DEFAULT_METRICS


SNAPSHOT_DAYS = (0, 4, 8)


@pytest.fixture(scope="module")
def small_base():
    """Base 24x24, 8 dias, adequada ao teste de integracao."""

    original = SimulationConfig()

    return replace(
        original,
        grid=GridConfig(
            rows=24,
            cols=24,
        ),
        disease=replace(
            original.disease,
            initial_infectious=2,
            initial_exposed=1,
        ),
        vaccination=replace(
            original.vaccination,
            doses_per_day=6,
            max_total_doses=24,
            protection_delay_days=1,
        ),
        days=8,
    )


@pytest.fixture(scope="module")
def small_plan():
    """3 estrategias x 2 atrasos x 2 replicas = 12 simulacoes."""

    return ExperimentConfig(
        detection_delays=(0, 3),
        replicates=2,
        base_seed=3100,
        seed_stride=101,
    )


@pytest.fixture(scope="module")
def bundle(small_base, small_plan):
    """Executa o experimento reduzido uma unica vez para os testes."""

    return run_experiments(
        base_config=small_base,
        experiment_config=small_plan,
        snapshot_days=SNAPSHOT_DAYS,
        save_results=False,
        progress=False,
    )


@pytest.fixture(scope="module")
def saved_bundle(
    tmp_path_factory,
    small_base,
    small_plan,
):
    """Executa um experimento reduzido e verifica exportacoes reais."""

    folder = tmp_path_factory.mktemp(
        "monte_carlo_export"
    )

    result = run_experiments(
        base_config=small_base,
        experiment_config=small_plan,
        snapshot_days=SNAPSHOT_DAYS,
        output_dir=folder,
        save_results=True,
        progress=False,
    )

    return result, folder


# ============================================================
# 1. PLANO EXPERIMENTAL E EXECUCAO
# ============================================================

def test_full_plan_has_360_simulations_without_executing_it():

    plan = ExperimentConfig()

    assert plan.replicates == 30

    assert plan.detection_delays == (
        0, 2, 5, 8
    )

    assert set(plan.strategies) == set(
        VaccinationStrategy
    )

    assert (
        len(plan.strategies)
        * len(plan.detection_delays)
        * plan.replicates
    ) == 360


def test_small_experiment_has_exactly_twelve_simulations(bundle):

    assert isinstance(
        bundle,
        ExperimentResults,
    )

    assert len(bundle.runs) == 12

    assert bundle.output_dir is None


def test_experiment_contains_all_requested_scenarios(bundle):

    actual = set(zip(
        bundle.runs["strategy"],
        bundle.runs["detection_delay_days"],
    ))

    expected = {
        (strategy.value, delay)
        for strategy in VaccinationStrategy
        for delay in (0, 3)
    }

    assert actual == expected


def test_each_scenario_has_exactly_two_replicas(bundle):

    sizes = bundle.runs.groupby(
        [
            "strategy",
            "detection_delay_days",
        ]
    ).size()

    assert (sizes == 2).all()

    assert len(sizes) == 6


def test_scenario_replica_identifiers_are_unique(bundle):

    assert not bundle.runs.duplicated(
        [
            "strategy",
            "detection_delay_days",
            "replicate",
        ]
    ).any()

    assert set(bundle.runs["replicate"]) == {
        0, 1
    }


def test_seeds_are_paired_across_strategies_and_delays(
    bundle,
    small_plan,
):

    for replicate, group in bundle.runs.groupby(
        "replicate"
    ):

        assert group["seed"].nunique() == 1

        assert int(group["seed"].iloc[0]) == (
            small_plan.seed_for_replicate(
                int(replicate)
            )
        )

        assert len(group) == 6


def test_different_replicates_have_different_seeds(bundle):

    assert (
        bundle.runs.groupby("replicate")["seed"]
        .first()
        .nunique()
    ) == 2


def test_metadata_preserves_configured_parameters(
    bundle,
    small_base,
):

    runs = bundle.runs

    for field, value in (
        ("population", 576),
        ("simulation_days", 8),
        ("rows", 24),
        ("cols", 24),
        ("beta", small_base.disease.beta),
        ("sigma", small_base.disease.sigma),
        ("gamma", small_base.disease.gamma),
        ("ring_radius", small_base.vaccination.ring_radius),
        ("vaccine_efficacy", small_base.vaccination.efficacy),
        ("protection_delay_days", 1),
    ):

        assert np.allclose(
            runs[field].to_numpy(dtype=float),
            value,
        )


def test_experiment_does_not_mutate_base_config_or_plan(
    small_base,
    small_plan,
    bundle,
):

    assert small_base.days == 8

    assert (
        small_base.vaccination.strategy
        == VaccinationStrategy.NONE
    )

    assert small_base.detection.delay_days == 2

    assert small_plan.detection_delays == (
        0, 3
    )

    assert small_plan.replicates == 2


def test_control_never_administers_doses(bundle):

    control = bundle.runs.loc[
        bundle.runs.strategy == "none"
    ]

    assert (
        control["doses_administered"] == 0
    ).all()

    assert (
        control["dose_utilization"] == 0
    ).all()


def test_doses_respect_daily_and_total_budgets(
    bundle,
    small_base,
):

    assert (
        bundle.runs["doses_administered"] <= 24
    ).all()

    assert (
        bundle.daily["doses_today"] <= 6
    ).all()

    assert (
        bundle.daily["cumulative_doses"] <= 24
    ).all()

    assert (
        bundle.daily["doses_today"] >= 0
    ).all()

    assert small_base.vaccination.max_total_doses == 24


def test_dose_utilization_is_actual_doses_divided_by_budget(bundle):

    runs = bundle.runs

    np.testing.assert_allclose(
        runs["dose_utilization"].to_numpy(),
        (
            runs["doses_administered"]
            / runs["max_total_doses"]
        ).to_numpy(),
    )


def test_attack_rate_and_cumulative_infections_are_consistent(bundle):

    runs = bundle.runs

    assert (
        runs["cumulative_infections"]
        >= runs["initial_infections"]
    ).all()

    np.testing.assert_allclose(
        runs["attack_rate"].to_numpy(),
        (
            runs["cumulative_infections"]
            / runs["population"]
        ).to_numpy(),
    )

    assert runs["attack_rate"].between(
        0, 1
    ).all()


def test_peak_and_end_states_remain_physically_possible(bundle):

    runs = bundle.runs

    assert (
        runs["peak_infectious"]
        <= runs["population"]
    ).all()

    assert runs["peak_infectious"].ge(
        0
    ).all()

    assert runs["peak_day"].between(
        0, 8
    ).all()

    assert runs["active_cases_at_end"].between(
        0, 576
    ).all()


def test_control_epidemic_is_same_across_delays_with_same_seed(bundle):

    control = bundle.runs.loc[
        bundle.runs.strategy == "none"
    ]

    for _, group in control.groupby("replicate"):

        assert (
            group["cumulative_infections"].nunique()
            == 1
        )

        assert (
            group["peak_infectious"].nunique()
            == 1
        )

        assert (
            group["peak_day"].nunique()
            == 1
        )


# ============================================================
# 2. TRAJETORIAS DIARIAS E RESUMOS TEMPORAIS
# ============================================================

def test_daily_table_has_one_row_per_simulated_day_and_run(bundle):

    assert len(bundle.daily) == 12 * 9

    assert set(bundle.daily["day"]) == set(
        range(9)
    )


def test_daily_rows_are_unique_per_scenario_replica_and_day(bundle):

    assert not bundle.daily.duplicated(
        [
            "strategy",
            "detection_delay_days",
            "replicate",
            "day",
        ]
    ).any()


def test_every_trajectory_has_all_consecutive_days(bundle):

    for _, group in bundle.daily.groupby(
        [
            "strategy",
            "detection_delay_days",
            "replicate",
        ]
    ):

        assert group["day"].tolist() == list(
            range(9)
        )


def test_daily_records_preserve_replicate_seeds(
    bundle,
    small_plan,
):

    for replicate, group in bundle.daily.groupby(
        "replicate"
    ):

        assert group["seed"].nunique() == 1

        assert int(group["seed"].iloc[0]) == (
            small_plan.seed_for_replicate(
                int(replicate)
            )
        )


def test_daily_history_preserves_population(bundle):

    totals = bundle.daily[
        ["S", "E", "I", "R"]
    ].sum(axis=1)

    assert (totals == 576).all()

    assert (
        bundle.daily[["S", "E", "I", "R"]] >= 0
    ).all().all()


def test_daily_infection_count_equals_population_minus_susceptibles(bundle):

    assert (
        bundle.daily["cumulative_infections"]
        == 576 - bundle.daily["S"]
    ).all()


def test_daily_event_day_has_expected_alignment(bundle):

    assert (
        bundle.daily["event_day"]
        == bundle.daily["day"] - 1
    ).all()


def test_final_daily_rows_match_simulation_summaries(bundle):

    final = bundle.daily.loc[
        bundle.daily.day == 8
    ]

    merged = final.merge(
        bundle.runs,
        on=[
            "strategy",
            "detection_delay_days",
            "replicate",
            "seed",
        ],
        suffixes=(
            "_daily",
            "_run",
        ),
        validate="one_to_one",
    )

    assert len(merged) == 12

    assert (
        merged["cumulative_infections_daily"]
        == merged["cumulative_infections_run"]
    ).all()

    assert (
        merged["cumulative_doses"]
        == merged["doses_administered"]
    ).all()

    assert (
        merged["cumulative_detections"]
        == merged["total_detected"]
    ).all()


def test_daily_summary_has_expected_groups_and_metrics(bundle):

    assert len(bundle.daily_summary) == (
        6 * 9 * len(DAILY_METRICS)
    )

    assert set(bundle.daily_summary["metric"]) == set(
        DAILY_METRICS
    )

    assert (
        bundle.daily_summary["n"] == 2
    ).all()


@pytest.mark.parametrize(
    "metric",
    [
        "S",
        "E",
        "I",
        "R",
        "cumulative_doses",
    ],
)
def test_daily_summary_means_match_independent_grouping(
    bundle,
    metric,
):

    original = bundle.daily.loc[
        (bundle.daily.strategy == "ring")
        & (bundle.daily.detection_delay_days == 3)
        & (bundle.daily.day == 4),
        metric,
    ]

    summary = bundle.daily_summary.loc[
        (bundle.daily_summary.strategy == "ring")
        & (bundle.daily_summary.detection_delay_days == 3)
        & (bundle.daily_summary.day == 4)
        & (bundle.daily_summary.metric == metric),
        "mean",
    ]

    assert len(original) == 2

    assert len(summary) == 1

    assert float(summary.iloc[0]) == pytest.approx(
        float(original.mean())
    )


def test_daily_summary_ci_is_well_ordered_when_defined(bundle):

    table = bundle.daily_summary

    valid = table[
        [
            "ci95_low",
            "ci95_high",
        ]
    ].notna().all(axis=1)

    assert (
        table.loc[valid, "ci95_low"]
        <= table.loc[valid, "ci95_high"]
    ).all()


# ============================================================
# 3. ESTATISTICAS DE CENARIOS E COMPARACOES PAREADAS
# ============================================================

def test_scenario_summary_has_all_default_metrics(bundle):

    table = bundle.scenario_summary

    assert len(table) == (
        6 * len(DEFAULT_METRICS)
    )

    assert set(table["metric"]) == set(
        DEFAULT_METRICS
    )

    assert (
        table["n_total"] == 2
    ).all()

    assert (
        table["n"] == 2
    ).all()


@pytest.mark.parametrize(
    "metric",
    [
        "attack_rate",
        "cumulative_infections",
        "doses_administered",
    ],
)
def test_scenario_summary_means_match_independent_calculation(
    bundle,
    metric,
):

    raw = bundle.runs.loc[
        (bundle.runs.strategy == "random")
        & (bundle.runs.detection_delay_days == 0),
        metric,
    ]

    expected = float(raw.mean())

    rows = bundle.scenario_summary.loc[
        (bundle.scenario_summary.strategy == "random")
        & (bundle.scenario_summary.detection_delay_days == 0)
        & (bundle.scenario_summary.metric == metric)
    ]

    assert len(rows) == 1

    assert float(rows.iloc[0]["mean"]) == pytest.approx(
        expected
    )


def test_paired_table_has_one_row_per_delay_and_metric(bundle):

    table = bundle.paired_comparisons

    assert len(table) == (
        2 * len(DEFAULT_METRICS)
    )

    assert set(table["metric"]) == set(
        DEFAULT_METRICS
    )

    assert (
        table["target"] == "ring"
    ).all()

    assert (
        table["reference"] == "random"
    ).all()

    assert (
        table["n_total_pairs"] == 2
    ).all()

    assert (
        table["n_valid_pairs"] == 2
    ).all()


@pytest.mark.parametrize(
    "metric",
    [
        "cumulative_infections",
        "attack_rate",
        "doses_administered",
    ],
)
def test_paired_differences_match_explicit_subtraction(
    bundle,
    metric,
):

    raw = bundle.runs

    for delay in (0, 3):

        sub = raw.loc[
            (raw.detection_delay_days == delay)
            & raw.strategy.isin(
                ("ring", "random")
            )
        ]

        wide = sub.pivot(
            index="replicate",
            columns="strategy",
            values=metric,
        )

        differences = (
            wide["ring"] - wide["random"]
        )

        row = bundle.paired_comparisons.loc[
            (
                bundle.paired_comparisons.detection_delay_days
                == delay
            )
            & (
                bundle.paired_comparisons.metric
                == metric
            )
        ]

        assert len(row) == 1

        assert float(
            row.iloc[0]["mean_difference"]
        ) == pytest.approx(
            float(differences.mean())
        )

        assert float(
            row.iloc[0]["mean_target"]
        ) == pytest.approx(
            float(wide["ring"].mean())
        )

        assert float(
            row.iloc[0]["mean_reference"]
        ) == pytest.approx(
            float(wide["random"].mean())
        )


def test_paired_comparisons_keep_dose_use_as_separate_metric(bundle):

    table = bundle.paired_comparisons

    assert "doses_administered" in set(
        table.metric
    )

    assert "cumulative_infections" in set(
        table.metric
    )

    assert "dose_utilization" in set(
        table.metric
    )


# ============================================================
# 4. ANALISE ESPACIAL E CRITERIOS DE AJUSTE
# ============================================================

def test_spatial_table_covers_every_snapshot_pattern_and_run(bundle):

    assert len(bundle.spatial) == (
        12
        * len(SNAPSHOT_DAYS)
        * len(SPATIAL_PATTERNS)
    )

    assert set(bundle.spatial["day"]) == set(
        SNAPSHOT_DAYS
    )

    assert set(bundle.spatial["pattern"]) == set(
        SPATIAL_PATTERNS
    )


def test_spatial_rows_have_unique_identifiers(bundle):

    assert not bundle.spatial.duplicated(
        [
            "strategy",
            "detection_delay_days",
            "replicate",
            "day",
            "pattern",
        ]
    ).any()


def test_spatial_counts_and_scales_are_valid(
    bundle,
    small_base,
):

    assert bundle.spatial[
        "occupied_cells"
    ].between(0, 576).all()

    assert (
        bundle.spatial["valid_scales"] >= 0
    ).all()

    for size in small_base.spatial.box_sizes:

        column = f"boxes_{size}"

        assert column in bundle.spatial.columns

        assert (
            bundle.spatial[column] >= 0
        ).all()


def test_spatial_status_is_explicit_and_valid(bundle):

    allowed = {
        "ok",
        "empty",
        "constant_box_count",
        "insufficient_scales",
        "weak_fit",
        "outside_2d_range",
    }

    assert set(
        bundle.spatial["fit_status"]
    ).issubset(allowed)


def test_spatial_summary_has_correct_number_of_groups(bundle):

    assert len(bundle.spatial_summary) == (
        6 * len(SNAPSHOT_DAYS) * 2
    )

    assert set(
        bundle.spatial_summary["pattern"]
    ) == set(SPATIAL_PATTERNS)


def test_spatial_summary_preserves_denominators_and_exclusions(bundle):

    table = bundle.spatial_summary

    assert (
        table["n_total"] == 2
    ).all()

    assert (
        table["n_fit_ok"] >= 0
    ).all()

    assert (
        table["n_fit_ok"]
        <= table["n_total"]
    ).all()

    assert (
        table["n_fit_ok"]
        + table["n_discarded"]
        == table["n_total"]
    ).all()

    assert (
        table["n_empty"]
        <= table["n_discarded"]
    ).all()


def test_only_accepted_spatial_fits_enter_dimension_mean(bundle):

    summary = bundle.spatial_summary

    for _, row in summary.iterrows():

        raw = bundle.spatial.loc[
            (bundle.spatial.strategy == row.strategy)
            & (
                bundle.spatial.detection_delay_days
                == row.detection_delay_days
            )
            & (bundle.spatial.day == row.day)
            & (bundle.spatial.pattern == row.pattern)
        ]

        accepted = raw.loc[
            (raw.fit_status == "ok")
            & np.isfinite(
                raw.dimension_boxcount
            )
        ]

        assert len(accepted) == row.n_fit_ok

        if accepted.empty:

            assert np.isnan(
                row.mean_dimension
            )

            assert np.isnan(
                row.ci95_low
            )

        else:

            assert row.mean_dimension == pytest.approx(
                float(
                    accepted.dimension_boxcount.mean()
                )
            )


def test_spatial_estimates_not_interpreted_as_always_defined(bundle):

    table = bundle.spatial

    invalid = table.loc[
        table.fit_status.isin(
            (
                "empty",
                "constant_box_count",
                "insufficient_scales",
            )
        )
    ]

    if not invalid.empty:

        assert invalid[
            "dimension_boxcount"
        ].isna().all()


# ============================================================
# 5. EXPORTACAO, MANIFESTO E REPRODUTIBILIDADE
# ============================================================

def test_exported_files_exist_in_expected_directories(saved_bundle):

    _, root = saved_bundle

    expected = (
        "results/simulation_runs.csv",
        "results/daily_trajectories.csv",
        "results/spatial_measurements.csv",
        "summaries/scenario_summary.csv",
        "summaries/paired_strategies.csv",
        "summaries/daily_summary.csv",
        "summaries/spatial_summary.csv",
        "experiment_manifest.json",
    )

    for relative_path in expected:

        assert (
            root / relative_path
        ).is_file(), relative_path


def test_returned_output_directory_is_the_requested_path(saved_bundle):

    result, root = saved_bundle

    assert Path(result.output_dir) == root


@pytest.mark.parametrize(
    "relative,attribute",
    [
        ("results/simulation_runs.csv", "runs"),
        ("results/daily_trajectories.csv", "daily"),
        ("results/spatial_measurements.csv", "spatial"),
        ("summaries/scenario_summary.csv", "scenario_summary"),
        ("summaries/paired_strategies.csv", "paired_comparisons"),
        ("summaries/daily_summary.csv", "daily_summary"),
        ("summaries/spatial_summary.csv", "spatial_summary"),
    ],
)
def test_exported_csv_roundtrips_rows_and_columns(
    saved_bundle,
    relative,
    attribute,
):

    result, root = saved_bundle

    exported = pd.read_csv(
        root / relative
    )

    original = getattr(
        result,
        attribute,
    )

    assert len(exported) == len(original)

    assert list(exported.columns) == list(
        original.columns
    )


def test_exported_runs_preserve_paired_seeds(saved_bundle):

    _, root = saved_bundle

    runs = pd.read_csv(
        root / "results/simulation_runs.csv"
    )

    assert runs.groupby(
        "replicate"
    )["seed"].nunique().eq(1).all()


def test_manifest_matches_configs_and_requested_snapshots(
    saved_bundle,
    small_base,
    small_plan,
):

    _, root = saved_bundle

    manifest = json.loads(
        (
            root / "experiment_manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    assert manifest[
        "total_simulations"
    ] == 12

    assert manifest[
        "snapshot_days"
    ] == list(SNAPSHOT_DAYS)

    assert manifest[
        "experiment_config"
    ]["replicates"] == 2

    assert manifest[
        "experiment_config"
    ]["detection_delays"] == [0, 3]

    assert manifest[
        "experiment_config"
    ]["base_seed"] == small_plan.base_seed

    assert manifest[
        "base_config"
    ]["grid"]["rows"] == small_base.grid.rows

    assert manifest[
        "base_config"
    ]["days"] == 8

    assert set(
        manifest["spatial_patterns"]
    ) == set(SPATIAL_PATTERNS)


def test_manifest_strategies_are_readable_strings(saved_bundle):

    _, root = saved_bundle

    manifest = json.loads(
        (
            root / "experiment_manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    strategies = manifest[
        "experiment_config"
    ]["strategies"]

    assert set(strategies) == {
        "none",
        "random",
        "ring",
    }


def test_identical_configs_reproduce_results(
    small_base,
    small_plan,
    bundle,
):

    second = run_experiments(
        base_config=small_base,
        experiment_config=small_plan,
        snapshot_days=SNAPSHOT_DAYS,
        save_results=False,
        progress=False,
    )

    for attribute in (
        "runs",
        "daily",
        "spatial",
        "scenario_summary",
        "paired_comparisons",
        "daily_summary",
        "spatial_summary",
    ):

        pd.testing.assert_frame_equal(
            getattr(
                bundle,
                attribute,
            ),
            getattr(
                second,
                attribute,
            ),
        )


def test_save_results_false_creates_no_files(
    tmp_path,
    small_base,
    small_plan,
):

    target = tmp_path / "do_not_create"

    result = run_experiments(
        small_base,
        small_plan,
        snapshot_days=(0, 8),
        output_dir=target,
        save_results=False,
        progress=False,
    )

    assert result.output_dir is None

    assert not target.exists()


@pytest.mark.parametrize(
    "progress",
    [False, True],
)
def test_progress_option_controls_console_messages(
    capsys,
    small_base,
    progress,
):

    plan = ExperimentConfig(
        detection_delays=(0,),
        replicates=1,
    )

    run_experiments(
        base_config=small_base,
        experiment_config=plan,
        snapshot_days=(0, 8),
        save_results=False,
        progress=progress,
    )

    output = capsys.readouterr().out

    assert (
        "Simulacoes concluidas:" in output
    ) is progress


def test_default_snapshot_schedule_contains_initial_and_final_days():

    days = _default_snapshot_days(
        180
    )

    assert 0 in days
    assert 180 in days

    assert tuple(
        sorted(set(days))
    ) == days

    assert (
        5 in days
        and 30 in days
        and 90 in days
    )


@pytest.mark.parametrize(
    "days,expected",
    [
        (1, (0, 1)),
        (5, (0, 5)),
        (8, (0, 5, 8)),
    ],
)
def test_default_snapshot_schedule_respects_simulation_horizon(
    days,
    expected,
):

    assert _default_snapshot_days(
        days
    ) == expected


# ============================================================
# 6. PROTECOES CONTRA EXPERIMENTOS INVALIDOS
# ============================================================

@pytest.mark.parametrize(
    "invalid",
    [3, {}, "SEIR"],
)
def test_invalid_base_config_is_rejected(
    invalid,
    small_plan,
):

    with pytest.raises(TypeError):

        run_experiments(
            base_config=invalid,
            experiment_config=small_plan,
        )


@pytest.mark.parametrize(
    "invalid",
    [3, {}, "SEIR"],
)
def test_invalid_plan_type_is_rejected(
    invalid,
    small_base,
):

    with pytest.raises(TypeError):

        run_experiments(
            base_config=small_base,
            experiment_config=invalid,
        )


@pytest.mark.parametrize(
    "strategies",
    [
        (VaccinationStrategy.RANDOM,),
        (VaccinationStrategy.RING,),
        (
            VaccinationStrategy.NONE,
            VaccinationStrategy.RING,
        ),
    ],
)
def test_comparison_requires_both_random_and_ring(
    strategies,
    small_base,
):

    plan = ExperimentConfig(
        strategies=strategies,
        replicates=1,
    )

    with pytest.raises(
        ValueError,
        match="RING e RANDOM",
    ):

        run_experiments(
            base_config=small_base,
            experiment_config=plan,
        )


def test_duplicate_strategy_is_rejected(small_base):

    plan = ExperimentConfig(
        detection_delays=(0,),
        strategies=(
            VaccinationStrategy.RANDOM,
            VaccinationStrategy.RING,
            VaccinationStrategy.RING,
        ),
        replicates=1,
    )

    with pytest.raises(
        ValueError,
        match="repetidas",
    ):

        run_experiments(
            base_config=small_base,
            experiment_config=plan,
        )


def test_duplicate_detection_delay_is_rejected(small_base):

    plan = ExperimentConfig(
        detection_delays=(0, 0),
        strategies=(
            VaccinationStrategy.RANDOM,
            VaccinationStrategy.RING,
        ),
        replicates=1,
    )

    with pytest.raises(
        ValueError,
        match="atrasos repetidos",
    ):

        run_experiments(
            base_config=small_base,
            experiment_config=plan,
        )


@pytest.mark.parametrize(
    "bad_days",
    [
        (-1,),
        (9,),
        (0, 9),
        (0.5,),
        (True,),
        (0, 0),
        (3, 3),
    ],
)
def test_invalid_snapshot_days_are_rejected(
    bad_days,
    small_base,
    small_plan,
):

    with pytest.raises(
        ValueError,
        match="snapshot_days",
    ):

        run_experiments(
            base_config=small_base,
            experiment_config=small_plan,
            snapshot_days=bad_days,
            save_results=False,
            progress=False,
        )
