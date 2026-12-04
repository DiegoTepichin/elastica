import numpy as np
import pandas as pd
import pytest

from elastica.simulate import SimulationConfig, simulate


def test_shape_and_columns() -> None:
    sim = simulate(SimulationConfig(n_products=3, n_days=100))

    assert list(sim.transactions.columns) == [
        "date",
        "product",
        "price",
        "quantity",
        "promo",
        "unit_cost",
    ]
    assert len(sim.transactions) == 300
    assert sorted(sim.true_elasticity) == ["SKU-001", "SKU-002", "SKU-003"]


def test_elasticities_span_the_configured_range() -> None:
    sim = simulate(SimulationConfig(n_products=3, elasticity_range=(-2.0, -1.0)))

    assert list(sim.true_elasticity.values()) == [-2.0, -1.5, -1.0]


def test_is_reproducible() -> None:
    first = simulate(SimulationConfig(n_days=50)).transactions
    second = simulate(SimulationConfig(n_days=50)).transactions

    pd.testing.assert_frame_equal(first, second)


def test_price_and_demand_are_confounded_by_season() -> None:
    frame = simulate(SimulationConfig(n_products=1)).transactions
    month = frame["date"].dt.month
    summer = frame[month.isin([6, 7, 8])]
    winter = frame[month.isin([12, 1, 2])]

    assert summer["price"].mean() > winter["price"].mean()
    assert summer["quantity"].mean() > winter["quantity"].mean()


def test_naive_regression_is_biased_toward_zero() -> None:
    sim = simulate(SimulationConfig(n_products=1))
    frame = sim.transactions
    slope = np.polyfit(np.log(frame["price"]), np.log(frame["quantity"].clip(lower=1)), 1)[0]

    assert slope > sim.true_elasticity["SKU-001"] + 0.5


def test_sales_peaks_raise_price_and_demand() -> None:
    frame = simulate(SimulationConfig(n_products=1)).transactions
    day = frame["date"].dt.day_of_year
    peak = frame[day.between(354, 360)]
    before = frame[day.between(330, 345)]

    assert peak["price"].mean() > 1.15 * before["price"].mean()
    assert peak["quantity"].mean() > 1.5 * before["quantity"].mean()


def test_autocorrelation_defaults_to_independent_noise() -> None:
    config = SimulationConfig()

    assert config.price_autocorrelation == 0.0
    assert config.demand_autocorrelation == 0.0


def test_autocorrelated_noise_changes_the_data_but_not_its_shape() -> None:
    independent = simulate(SimulationConfig(n_products=1, n_days=200)).transactions
    persistent = simulate(
        SimulationConfig(
            n_products=1, n_days=200, price_autocorrelation=0.6, demand_autocorrelation=0.6
        )
    ).transactions

    assert persistent.shape == independent.shape
    assert not persistent["price"].equals(independent["price"])


def test_price_noise_follows_the_configured_autocorrelation() -> None:
    config = SimulationConfig(
        n_products=1,
        n_days=20_000,
        season_on_price=0,
        peak_on_price=0,
        promo_rate=0,
        price_autocorrelation=0.7,
    )
    log_price = np.log(simulate(config).transactions["price"].to_numpy())
    noise = log_price - log_price.mean()

    assert np.corrcoef(noise[:-1], noise[1:])[0, 1] == pytest.approx(0.7, abs=0.03)
    assert noise.std() == pytest.approx(config.price_noise, rel=0.05)


@pytest.mark.parametrize("field", ["price_autocorrelation", "demand_autocorrelation"])
@pytest.mark.parametrize("value", [1.0, -1.0, 1.5])
def test_rejects_autocorrelation_outside_the_unit_interval(field: str, value: float) -> None:
    with pytest.raises(ValueError, match="autocorrelation"):
        SimulationConfig(**{field: value})  # type: ignore[arg-type]
