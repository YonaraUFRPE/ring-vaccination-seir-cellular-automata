
"""Testes das estatisticas Monte Carlo e comparacoes pareadas do SEIR.

Executar na raiz do projeto:
    python -m pytest tests/test_statistics.py -v

As observacoes sao inteiramente sinteticas e servem SOMENTE para testar
as formulas e as regras de pareamento; nao sao resultados da pesquisa.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.statistics import (
    DEFAULT_METRICS,
    compare_paired_strategies,
    confidence_interval_95,
    results_to_dataframe,
    summarize_scenarios,
)


METRICS = (
    "cumulative_infections",
    "attack_rate",
    "doses_administered",
)


@pytest.fixture
def example_runs():
    """3 estrategias x 2 atrasos x 3 replicas, com sementes pareadas.

    Ring - Random em infeccoes:
        atraso 0: [-6, -9, -12]  -> media -9, DP 3
        atraso 5: [-3, -6, -9]   -> media -6, DP 3

    O controle NONE esta presente, mas nao entra na comparacao principal.
    """
    rows = []

    for delay in (0, 5):
        for replicate in range(3):
            seed = 10_000 + 17 * replicate
            baseline = 100 + 10 * delay + 4 * replicate

            gain = (
                (6 + 3 * replicate)
                if delay == 0
                else (3 + 3 * replicate)
            )

            for strategy in ("none", "random", "ring"):
                if strategy == "ring":
                    infections = baseline - gain
                    doses = 15 + replicate
                elif strategy == "random":
                    infections = baseline
                    doses = 25 + replicate
                else:
                    infections = baseline + 20
                    doses = 0

                rows.append({
                    "replicate": replicate,
                    "seed": seed,
                    "strategy": strategy,
                    "detection_delay_days": delay,
                    "cumulative_infections": infections,
                    "attack_rate": infections / 1000,
                    "doses_administered": doses,
                    # Replica 1 nao atingiu extincao no horizonte.
                    "extinction_day": (
                        np.nan
                        if replicate == 1
                        else 20 + replicate
                    ),
                })

    return pd.DataFrame.from_records(rows)


def pick(
    frame,
    *,
    strategy="ring",
    delay=0,
    metric="cumulative_infections",
):
    """Seleciona exatamente um indicador de um cenario."""

    selected = frame.loc[
        (frame["strategy"] == strategy)
        & (frame["detection_delay_days"] == delay)
        & (frame["metric"] == metric)
    ]

    assert len(selected) == 1

    return selected.iloc[0]


def pair_pick(
    frame,
    *,
    delay=0,
    metric="cumulative_infections",
):
    """Seleciona exatamente uma comparacao pareada."""

    selected = frame.loc[
        (frame["detection_delay_days"] == delay)
        & (frame["metric"] == metric)
    ]

    assert len(selected) == 1

    return selected.iloc[0]


# ============================================================
# 1. MEDIA, DESVIO-PADRAO E IC95 DA DISTRIBUICAO T
# ============================================================

def test_confidence_interval_uses_sample_standard_deviation():
    stats = confidence_interval_95([10, 20, 30])

    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(20)
    assert stats["std"] == pytest.approx(10)
    assert stats["sem"] == pytest.approx(10 / np.sqrt(3))


def test_95_confidence_interval_uses_student_t_not_normal_z():
    stats = confidence_interval_95([10, 20, 30])

    # Valor critico t(0.975; 2 gl) conhecido independentemente.
    margin = 4.302652729911275 * 10 / np.sqrt(3)

    assert stats["ci95_low"] == pytest.approx(20 - margin)
    assert stats["ci95_high"] == pytest.approx(20 + margin)


def test_two_observations_use_t_with_one_degree_of_freedom():
    stats = confidence_interval_95([10, 14])

    margin = 12.7062047361747 * 2

    assert stats["n"] == 2
    assert stats["mean"] == pytest.approx(12)
    assert stats["std"] == pytest.approx(np.sqrt(8))
    assert stats["ci95_low"] == pytest.approx(12 - margin)
    assert stats["ci95_high"] == pytest.approx(12 + margin)


def test_constant_values_yield_zero_width_confidence_interval():
    stats = confidence_interval_95([7, 7, 7, 7])

    assert stats["n"] == 4
    assert stats["mean"] == 7
    assert stats["std"] == 0
    assert stats["sem"] == 0
    assert stats["ci95_low"] == 7
    assert stats["ci95_high"] == 7


def test_single_observation_has_mean_but_undefined_variability():
    stats = confidence_interval_95([12])

    assert stats["n"] == 1
    assert stats["mean"] == 12

    for field in (
        "std",
        "sem",
        "ci95_low",
        "ci95_high",
    ):
        assert np.isnan(stats[field])


@pytest.mark.parametrize(
    "values",
    [
        [],
        [np.nan],
        [None, float("inf")],
        ["na", "", -np.inf],
    ],
)
def test_empty_or_nonfinite_samples_return_undefined_statistics(values):
    stats = confidence_interval_95(values)

    assert stats["n"] == 0

    for field in (
        "mean",
        "std",
        "sem",
        "ci95_low",
        "ci95_high",
    ):
        assert np.isnan(stats[field])


def test_missing_and_nonfinite_values_are_excluded_not_replaced_by_zero():
    stats = confidence_interval_95(
        [
            np.nan,
            None,
            np.inf,
            -np.inf,
            "sem registro",
            "4",
            "6",
            2,
        ]
    )

    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(4)
    assert stats["std"] == pytest.approx(2)


def test_confidence_interval_accepts_numpy_array_and_generator():
    expected = confidence_interval_95([1, 2, 3])

    for sample in (
        np.array([1, 2, 3]),
        (i for i in (1, 2, 3)),
    ):
        actual = confidence_interval_95(sample)

        assert actual["mean"] == expected["mean"]
        assert actual["ci95_high"] == pytest.approx(
            expected["ci95_high"]
        )


def test_confidence_interval_is_order_independent():
    first = confidence_interval_95([3, 20, 11, 8])
    second = confidence_interval_95([11, 8, 3, 20])

    for field in first:
        assert first[field] == pytest.approx(second[field])


def test_confidence_interval_is_not_arbitrarily_clipped_to_probability_bounds():
    stats = confidence_interval_95([0.0, 1.0])

    assert stats["mean"] == pytest.approx(0.5)
    assert stats["ci95_low"] < 0
    assert stats["ci95_high"] > 1


def test_negative_paired_differences_are_valid_numeric_inputs():
    stats = confidence_interval_95([-6, -9, -12])

    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(-9)
    assert stats["std"] == pytest.approx(3)


# ============================================================
# 2. RESUMO DOS CENARIOS MONTE CARLO
# ============================================================

def test_summary_creates_one_row_per_scenario_and_metric(example_runs):
    summary = summarize_scenarios(
        example_runs,
        metrics=METRICS,
    )

    assert len(summary) == 3 * 2 * len(METRICS)

    assert set(summary["strategy"]) == {
        "none",
        "random",
        "ring",
    }

    assert set(summary["detection_delay_days"]) == {
        0,
        5,
    }

    assert set(summary["metric"]) == set(METRICS)


def test_summary_of_known_infection_values_is_correct(example_runs):
    summary = summarize_scenarios(
        example_runs,
        metrics=("cumulative_infections",),
    )

    record = pick(
        summary,
        strategy="random",
        delay=0,
    )

    assert record["n_total"] == 3
    assert record["n"] == 3
    assert record["mean"] == pytest.approx(104)
    assert record["std"] == pytest.approx(4)


def test_summary_groups_delays_separately(example_runs):
    summary = summarize_scenarios(
        example_runs,
        metrics=("cumulative_infections",),
    )

    assert pick(
        summary,
        strategy="random",
        delay=0,
    )["mean"] == 104

    assert pick(
        summary,
        strategy="random",
        delay=5,
    )["mean"] == 154


def test_summary_keeps_dose_usage_separate_from_infection_count(example_runs):
    summary = summarize_scenarios(
        example_runs,
        metrics=METRICS,
    )

    ring_doses = pick(
        summary,
        strategy="ring",
        metric="doses_administered",
    )

    random_doses = pick(
        summary,
        strategy="random",
        metric="doses_administered",
    )

    assert ring_doses["mean"] == 16
    assert random_doses["mean"] == 26


def test_summary_rates_remain_in_original_fraction_units(example_runs):
    summary = summarize_scenarios(
        example_runs,
        metrics=("attack_rate",),
    )

    record = pick(
        summary,
        strategy="random",
        delay=0,
        metric="attack_rate",
    )

    assert record["mean"] == pytest.approx(0.104)


def test_summary_reports_missing_extinction_times_without_imputing_them(
    example_runs,
):
    summary = summarize_scenarios(
        example_runs,
        metrics=("extinction_day",),
    )

    row = pick(
        summary,
        metric="extinction_day",
    )

    assert row["n_total"] == 3
    assert row["n"] == 2
    assert row["mean"] == pytest.approx(21)


def test_summary_with_one_replica_does_not_invent_a_confidence_interval(
    example_runs,
):
    one_replica = example_runs.loc[
        example_runs.replicate == 0
    ]

    summary = summarize_scenarios(
        one_replica,
        metrics=("attack_rate",),
    )

    row = pick(
        summary,
        metric="attack_rate",
    )

    assert row["n"] == 1
    assert np.isnan(row["std"])
    assert np.isnan(row["ci95_low"])
    assert np.isnan(row["ci95_high"])


def test_summary_all_missing_metric_reports_n_zero(example_runs):
    data = example_runs.copy()

    data.loc[
        (data.strategy == "ring")
        & (data.detection_delay_days == 0),
        "extinction_day",
    ] = np.nan

    summary = summarize_scenarios(
        data,
        metrics=("extinction_day",),
    )

    row = pick(
        summary,
        metric="extinction_day",
    )

    assert row["n_total"] == 3
    assert row["n"] == 0
    assert np.isnan(row["mean"])
    assert np.isnan(row["ci95_low"])


def test_summary_does_not_depend_on_input_row_order(example_runs):
    a = summarize_scenarios(
        example_runs,
        metrics=METRICS,
    )

    b = summarize_scenarios(
        example_runs.sample(
            frac=1,
            random_state=32,
        ),
        metrics=METRICS,
    )

    pd.testing.assert_frame_equal(
        a,
        b,
        check_exact=False,
        atol=1e-12,
    )


def test_default_metric_names_match_simulation_summary_schema():
    for name in (
        "cumulative_infections",
        "attack_rate",
        "peak_infectious",
        "doses_administered",
        "dose_utilization",
        "active_cases_at_end",
    ):
        assert name in DEFAULT_METRICS


@pytest.mark.parametrize(
    "metrics",
    [
        (),
        ("attack_rate", "attack_rate"),
    ],
)
def test_summary_rejects_empty_or_duplicated_metric_names(
    example_runs,
    metrics,
):
    with pytest.raises(ValueError):
        summarize_scenarios(
            example_runs,
            metrics=metrics,
        )


def test_summary_rejects_unavailable_metric(example_runs):
    with pytest.raises(
        ValueError,
        match="Metricas ausentes",
    ):
        summarize_scenarios(
            example_runs,
            metrics=("r0_inventado",),
        )


def test_summary_rejects_empty_dataframe():
    with pytest.raises(ValueError):
        summarize_scenarios(
            pd.DataFrame(),
            metrics=("attack_rate",),
        )


def test_summary_rejects_missing_identity_column(example_runs):
    with pytest.raises(
        ValueError,
        match="Colunas obrigatorias",
    ):
        summarize_scenarios(
            example_runs.drop(
                columns="strategy",
            ),
            metrics=("attack_rate",),
        )


def test_summary_rejects_duplicate_scenario_replica(example_runs):
    duplicate = pd.concat(
        [
            example_runs,
            example_runs.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        summarize_scenarios(
            duplicate,
            metrics=("attack_rate",),
        )


@pytest.mark.parametrize(
    "invalid",
    [-1, 1.5, True, None],
)
def test_summary_rejects_invalid_replica_identifier(
    example_runs,
    invalid,
):
    data = example_runs.copy()

    data["replicate"] = data["replicate"].astype(object)
    data.at[0, "replicate"] = invalid

    with pytest.raises(ValueError):
        summarize_scenarios(
            data,
            metrics=("attack_rate",),
        )


@pytest.mark.parametrize(
    "invalid",
    [-1, 2.5, True, None],
)
def test_summary_rejects_invalid_detection_delay(
    example_runs,
    invalid,
):
    data = example_runs.copy()

    data["detection_delay_days"] = (
        data["detection_delay_days"].astype(object)
    )

    data.at[0, "detection_delay_days"] = invalid

    with pytest.raises(ValueError):
        summarize_scenarios(
            data,
            metrics=("attack_rate",),
        )


def test_summary_rejects_missing_seed_when_present(example_runs):
    data = example_runs.copy()

    data.at[0, "seed"] = np.nan

    with pytest.raises(
        ValueError,
        match="seed",
    ):
        summarize_scenarios(
            data,
            metrics=("attack_rate",),
        )


# ============================================================
# 3. COMPARACAO PAREADA: ANEL MENOS ALEATORIA
# ============================================================

def test_paired_difference_uses_replica_specific_subtraction(
    example_runs,
):
    comparison = compare_paired_strategies(
        example_runs,
        metrics=("cumulative_infections",),
    )

    row = pair_pick(
        comparison,
        delay=0,
    )

    assert row["target"] == "ring"
    assert row["reference"] == "random"

    assert row["n_total_pairs"] == 3
    assert row["n_valid_pairs"] == 3

    assert row["mean_difference"] == pytest.approx(-9)
    assert row["std_difference"] == pytest.approx(3)

    assert row["mean_target"] == pytest.approx(95)
    assert row["mean_reference"] == pytest.approx(104)


def test_paired_confidence_interval_is_calculated_from_differences(
    example_runs,
):
    comparison = compare_paired_strategies(
        example_runs,
        metrics=("cumulative_infections",),
    )

    row = pair_pick(
        comparison,
        delay=0,
    )

    margin = 4.302652729911275 * 3 / np.sqrt(3)

    assert row["ci95_low"] == pytest.approx(-9 - margin)
    assert row["ci95_high"] == pytest.approx(-9 + margin)


def test_paired_comparison_preserves_detection_delay_groups(example_runs):
    comparison = compare_paired_strategies(
        example_runs,
        metrics=("cumulative_infections",),
    )

    assert len(comparison) == 2

    assert pair_pick(
        comparison,
        delay=0,
    )["mean_difference"] == -9

    assert pair_pick(
        comparison,
        delay=5,
    )["mean_difference"] == -6


def test_reversing_comparison_reverses_sign(example_runs):
    forward = compare_paired_strategies(
        example_runs,
        metrics=("cumulative_infections",),
    )

    backward = compare_paired_strategies(
        example_runs,
        target="random",
        reference="ring",
        metrics=("cumulative_infections",),
    )

    assert pair_pick(
        forward
    )["mean_difference"] == -9

    assert pair_pick(
        backward
    )["mean_difference"] == 9


def test_paired_doses_are_reported_as_usage_not_effectiveness(
    example_runs,
):
    comparison = compare_paired_strategies(
        example_runs,
        metrics=("doses_administered",),
    )

    row = pair_pick(
        comparison,
        metric="doses_administered",
    )

    assert row["mean_target"] == 16
    assert row["mean_reference"] == 26
    assert row["mean_difference"] == -10

    assert row["ci95_low"] == pytest.approx(-10)
    assert row["ci95_high"] == pytest.approx(-10)


def test_paired_attack_rate_uses_fractions_not_percentage_points(
    example_runs,
):
    comparison = compare_paired_strategies(
        example_runs,
        metrics=("attack_rate",),
    )

    row = pair_pick(
        comparison,
        metric="attack_rate",
    )

    assert row["mean_difference"] == pytest.approx(-0.009)


def test_paired_result_is_independent_of_dataframe_order(example_runs):
    original = compare_paired_strategies(
        example_runs,
        metrics=METRICS,
    )

    shuffled = compare_paired_strategies(
        example_runs.sample(
            frac=1,
            random_state=13,
        ),
        metrics=METRICS,
    )

    pd.testing.assert_frame_equal(
        original,
        shuffled,
        check_exact=False,
        atol=1e-12,
    )


def test_paired_comparison_rejects_missing_replica(example_runs):
    data = example_runs.loc[
        ~(
            (example_runs.strategy == "ring")
            & (example_runs.detection_delay_days == 0)
            & (example_runs.replicate == 2)
        )
    ]

    with pytest.raises(
        ValueError,
        match="replicas diferentes",
    ):
        compare_paired_strategies(
            data,
            metrics=("attack_rate",),
        )


def test_paired_comparison_rejects_missing_strategy_in_one_delay(
    example_runs,
):
    data = example_runs.loc[
        ~(
            (example_runs.strategy == "ring")
            & (example_runs.detection_delay_days == 5)
        )
    ]

    with pytest.raises(
        ValueError,
        match="faltam simulacoes",
    ):
        compare_paired_strategies(
            data,
            metrics=("attack_rate",),
        )


def test_paired_comparison_rejects_different_seeds(example_runs):
    data = example_runs.copy()

    position = (
        (data.strategy == "ring")
        & (data.replicate == 1)
    )

    data.loc[position, "seed"] = 999_999

    with pytest.raises(
        ValueError,
        match="sementes nao coincidem",
    ):
        compare_paired_strategies(
            data,
            metrics=("attack_rate",),
        )


def test_paired_comparison_rejects_duplicate_replica(example_runs):
    data = pd.concat(
        [
            example_runs,
            example_runs.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        compare_paired_strategies(
            data,
            metrics=("attack_rate",),
        )


def test_paired_comparison_drops_incomplete_pairs_without_imputation(
    example_runs,
):
    data = example_runs.copy()

    data.loc[
        (data.strategy == "ring")
        & (data.detection_delay_days == 0)
        & (data.replicate == 1),
        "cumulative_infections",
    ] = np.nan

    comparison = compare_paired_strategies(
        data,
        metrics=("cumulative_infections",),
    )

    row = pair_pick(comparison)

    assert row["n_total_pairs"] == 3
    assert row["n_valid_pairs"] == 2

    assert row["mean_difference"] == pytest.approx(-9)
    assert row["mean_reference"] == pytest.approx(104)


def test_paired_comparison_single_valid_pair_has_no_confidence_interval(
    example_runs,
):
    data = example_runs.copy()

    mask = (
        (data.strategy == "ring")
        & (data.detection_delay_days == 0)
        & data.replicate.isin((1, 2))
    )

    data.loc[
        mask,
        "cumulative_infections",
    ] = np.nan

    row = pair_pick(
        compare_paired_strategies(
            data,
            metrics=("cumulative_infections",),
        )
    )

    assert row["n_total_pairs"] == 3
    assert row["n_valid_pairs"] == 1
    assert row["mean_difference"] == -6

    assert np.isnan(row["ci95_low"])
    assert np.isnan(row["ci95_high"])


def test_paired_comparison_all_missing_pairs_has_undefined_result(
    example_runs,
):
    data = example_runs.copy()

    data.loc[
        (data.strategy == "ring")
        & (data.detection_delay_days == 0),
        "cumulative_infections",
    ] = np.nan

    row = pair_pick(
        compare_paired_strategies(
            data,
            metrics=("cumulative_infections",),
        )
    )

    assert row["n_total_pairs"] == 3
    assert row["n_valid_pairs"] == 0

    assert np.isnan(row["mean_difference"])
    assert np.isnan(row["ci95_low"])


def test_paired_comparison_treats_nonnumeric_metric_as_missing(
    example_runs,
):
    data = example_runs.copy()

    data["cumulative_infections"] = (
        data["cumulative_infections"].astype(object)
    )

    data.loc[
        (data.strategy == "ring")
        & (data.detection_delay_days == 0)
        & (data.replicate == 1),
        "cumulative_infections",
    ] = "sem registro"

    row = pair_pick(
        compare_paired_strategies(
            data,
            metrics=("cumulative_infections",),
        )
    )

    assert row["n_valid_pairs"] == 2


def test_paired_comparison_without_seed_column_uses_replica_only(
    example_runs,
):
    # Se a seed estiver disponivel, sua igualdade sera verificada.
    # Sem a coluna, o pareamento sera apenas pelo indice da replica.
    comparison = compare_paired_strategies(
        example_runs.drop(
            columns="seed",
        ),
        metrics=("cumulative_infections",),
    )

    assert pair_pick(
        comparison
    )["mean_difference"] == -9


@pytest.mark.parametrize(
    "target,reference,error",
    [
        ("ring", "ring", ValueError),
        (42, "random", TypeError),
        ("ring", None, TypeError),
    ],
)
def test_paired_comparison_rejects_invalid_strategy_arguments(
    example_runs,
    target,
    reference,
    error,
):
    with pytest.raises(error):
        compare_paired_strategies(
            example_runs,
            target=target,
            reference=reference,
            metrics=("attack_rate",),
        )


@pytest.mark.parametrize(
    "metrics",
    [
        (),
        ("attack_rate", "attack_rate"),
    ],
)
def test_paired_comparison_rejects_invalid_metric_list(
    example_runs,
    metrics,
):
    with pytest.raises(ValueError):
        compare_paired_strategies(
            example_runs,
            metrics=metrics,
        )


def test_paired_comparison_rejects_missing_metric(example_runs):
    with pytest.raises(
        ValueError,
        match="Metricas ausentes",
    ):
        compare_paired_strategies(
            example_runs,
            metrics=("nao_existe",),
        )


# ============================================================
# 4. CONVERSAO DE RESULTADOS INDIVIDUAIS PARA DATAFRAME
# ============================================================

def fake_result(
    strategy,
    replicate,
    delay=2,
):
    """Substituto minimo de SimulationResult; nao roda simulacao."""

    return SimpleNamespace(
        summary={
            "strategy": strategy,
            "detection_delay_days": delay,
            "seed": 200 + replicate,
            "cumulative_infections": 50 - replicate,
        }
    )


def test_results_to_dataframe_adds_replicate_and_preserves_summary():
    runs = [
        (1, fake_result("ring", 1)),
        (0, fake_result("ring", 0)),
    ]

    frame = results_to_dataframe(runs)

    assert frame["replicate"].tolist() == [0, 1]
    assert frame["seed"].tolist() == [200, 201]

    assert frame["strategy"].tolist() == [
        "ring",
        "ring",
    ]

    assert frame["cumulative_infections"].tolist() == [
        50,
        49,
    ]


def test_results_to_dataframe_accepts_generator_input():
    runs = (
        (
            rep,
            fake_result("random", rep),
        )
        for rep in range(3)
    )

    frame = results_to_dataframe(runs)

    assert len(frame) == 3
    assert frame["replicate"].tolist() == [0, 1, 2]


def test_results_to_dataframe_accepts_same_replicate_in_different_strategies():
    runs = [
        (0, fake_result("ring", 0)),
        (0, fake_result("random", 0)),
    ]

    frame = results_to_dataframe(runs)

    assert len(frame) == 2

    assert set(frame["strategy"]) == {
        "random",
        "ring",
    }


def test_results_to_dataframe_does_not_mutate_original_summary():
    result = fake_result(
        "ring",
        0,
    )

    result_copy = dict(result.summary)

    results_to_dataframe([
        (0, result)
    ])

    assert result.summary == result_copy
    assert "replicate" not in result.summary


def test_results_to_dataframe_rejects_empty_input():
    with pytest.raises(
        ValueError,
        match="vazio",
    ):
        results_to_dataframe([])


@pytest.mark.parametrize(
    "bad_replica",
    [-1, True, 1.5, "0"],
)
def test_results_to_dataframe_rejects_invalid_replica(
    bad_replica,
):
    with pytest.raises(
        ValueError,
        match="replicate",
    ):
        results_to_dataframe([
            (
                bad_replica,
                fake_result("ring", 0),
            )
        ])


def test_results_to_dataframe_rejects_result_without_summary():
    with pytest.raises(
        TypeError,
        match="summary",
    ):
        results_to_dataframe([
            (0, object())
        ])


def test_results_to_dataframe_rejects_non_dict_summary():
    with pytest.raises(
        TypeError,
        match="summary",
    ):
        results_to_dataframe([
            (
                0,
                SimpleNamespace(
                    summary=[1, 2],
                ),
            )
        ])


def test_results_to_dataframe_rejects_replicate_inside_summary():
    result = fake_result(
        "ring",
        0,
    )

    result.summary["replicate"] = 0

    with pytest.raises(
        ValueError,
        match="replicate",
    ):
        results_to_dataframe([
            (0, result)
        ])


def test_results_to_dataframe_rejects_duplicate_scenario_replica():
    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        results_to_dataframe([
            (0, fake_result("ring", 0)),
            (0, fake_result("ring", 0)),
        ])


def test_results_to_dataframe_rejects_missing_identity_in_summary():
    result = SimpleNamespace(
        summary={
            "seed": 100,
            "strategy": "ring",
        }
    )

    with pytest.raises(
        ValueError,
        match="Colunas obrigatorias",
    ):
        results_to_dataframe([
            (0, result)
        ])
