from dataclasses import replace

import pytest

from elastica.simulate import SimulationConfig
from scripts.coverage_study import (
    TRUE_ELASTICITY,
    Condition,
    Replicate,
    conditions,
    markdown,
    study,
    summarize,
    wilson_interval,
)

TINY = Condition("test", "120 days", n_days=120)


@pytest.mark.parametrize(
    ("successes", "trials", "low", "high"),
    [(0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0), (5, 10, 0.2366, 0.7634)],
)
def test_wilson_interval_matches_reference_values(
    successes: int, trials: int, low: float, high: float
) -> None:
    assert wilson_interval(successes, trials) == pytest.approx((low, high), abs=1e-4)


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 10), (11, 10)])
def test_wilson_interval_rejects_impossible_counts(successes: int, trials: int) -> None:
    with pytest.raises(ValueError, match="trials"):
        wilson_interval(successes, trials)


def test_baseline_is_the_default_simulation() -> None:
    baseline = conditions()[0]
    default = SimulationConfig(
        n_products=1, elasticity_range=(TRUE_ELASTICITY, TRUE_ELASTICITY), seed=4
    )

    assert baseline.axis == "baseline"
    assert baseline.promo_control
    assert baseline.config(4) == default


def test_every_condition_is_run_with_and_without_the_promo_control() -> None:
    names = [c.name for c in conditions()]

    assert len(names) == len(set(names))
    assert "baseline: 730 days, confounding x1, rho 0, random folds, without promo" in names
    assert any("rho 0.9" in name and "time folds" in name for name in names)


def test_summarize_counts_coverage_bias_and_spread() -> None:
    replicates = [
        Replicate(0, TRUE_ELASTICITY - 0.1, 0.05, covered=False),
        Replicate(1, TRUE_ELASTICITY + 0.1, 0.05, covered=False),
        Replicate(2, TRUE_ELASTICITY, 0.05, covered=True),
        Replicate(3, TRUE_ELASTICITY, 0.05, covered=True),
    ]

    summary = summarize(TINY, replicates)

    assert (summary.covered, summary.replicates, summary.coverage) == (2, 4, 0.5)
    assert summary.coverage_low < 0.5 < summary.coverage_high
    assert summary.bias == pytest.approx(0.0, abs=1e-12)
    assert summary.empirical_sd == pytest.approx(0.0816, abs=1e-4)
    assert summary.se_ratio == pytest.approx(0.05 / 0.0816, abs=1e-3)
    assert summary.oracle_coverage == 1.0


def test_small_study_is_reproducible_and_consistent() -> None:
    plan = [(TINY, 3), (replace(TINY, promo_control=False), 2)]

    first = study(plan)
    second = study(plan)

    assert first == second
    assert [len(replicates) for _, replicates in first] == [3, 2]
    assert [r.seed for r in first[0][1]] == [0, 1, 2]
    for summary, replicates in first:
        assert summary.covered == sum(r.covered for r in replicates)
        assert summary.coverage_low <= summary.coverage <= summary.coverage_high
    table = markdown([summary for summary, _ in first])
    assert table.count("\n") == 4
    assert "test: 120 days, without promo" in table
