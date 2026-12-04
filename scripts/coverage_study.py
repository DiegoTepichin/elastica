"""Monte Carlo coverage of elastica's confidence intervals on simulated data with a known truth.

Usage: uv run python scripts/coverage_study.py [--replicates N] [--baseline-replicates N]
       [--workers N] [--out DIR]

Each condition changes one setting of a baseline (730 days, default confounding, independent
noise, random folds) and is run with and without the ``promo`` control. Replicate ``r`` uses
simulation seed ``r`` in every condition, so conditions differ only in the setting they change.
Writes ``results.json`` and ``results.md`` to ``--out`` (default ``docs/coverage``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

import numpy as np

from elastica import EstimateOptions, Folds, Schema, SimulationConfig, estimate, prepare, simulate

TRUE_ELASTICITY = -1.8
CONFIDENCE = 0.95
Z = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2)
DEFAULT_CONFIG = SimulationConfig()


@dataclass(frozen=True, slots=True)
class Condition:
    axis: str
    label: str
    n_days: int = 730
    confounding: float = 1.0
    """Multiplier on how strongly season and sales peaks move both price and demand."""
    peaks: bool = True
    price_autocorrelation: float = 0.0
    demand_autocorrelation: float = 0.0
    folds: Folds = Folds.RANDOM
    promo_control: bool = True

    @property
    def name(self) -> str:
        control = "with promo" if self.promo_control else "without promo"
        return f"{self.axis}: {self.label}, {control}"

    def config(self, seed: int) -> SimulationConfig:
        peak = self.confounding if self.peaks else 0.0
        return SimulationConfig(
            n_products=1,
            n_days=self.n_days,
            elasticity_range=(TRUE_ELASTICITY, TRUE_ELASTICITY),
            season_on_price=DEFAULT_CONFIG.season_on_price * self.confounding,
            season_on_demand=DEFAULT_CONFIG.season_on_demand * self.confounding,
            peak_on_price=DEFAULT_CONFIG.peak_on_price * peak,
            peak_on_demand=DEFAULT_CONFIG.peak_on_demand * peak,
            price_autocorrelation=self.price_autocorrelation,
            demand_autocorrelation=self.demand_autocorrelation,
            seed=seed,
        )


@dataclass(frozen=True, slots=True)
class Replicate:
    seed: int
    elasticity: float
    std_error: float
    covered: bool


@dataclass(frozen=True, slots=True)
class Summary:
    condition: str
    replicates: int
    covered: int
    coverage: float
    coverage_low: float
    """Wilson 95% interval of the coverage rate: the Monte Carlo error bar."""
    coverage_high: float
    bias: float
    bias_std_error: float
    empirical_sd: float
    """Standard deviation of the estimates across replicates."""
    mean_std_error: float
    """Average standard error that elastica reported."""
    se_ratio: float
    """mean_std_error / empirical_sd: below 1 means the intervals are too narrow."""
    oracle_coverage: float
    """Coverage of the reported centre with the empirical SD as the standard error."""


def conditions() -> list[Condition]:
    base = Condition("baseline", "730 days, confounding x1, rho 0, random folds")
    sweeps = [
        base,
        *(replace(base, axis="sample size", label=f"{n} days", n_days=n) for n in (365, 1460)),
        *(
            replace(base, axis="confounding", label=f"x{k:g}", confounding=k)
            for k in (0.0, 0.5, 2.0)
        ),
        replace(base, axis="confounding", label="x1 without sales peaks", peaks=False),
        *(
            replace(
                base,
                axis="autocorrelation",
                label=f"rho {rho:g}",
                price_autocorrelation=rho,
                demand_autocorrelation=rho,
            )
            for rho in (0.3, 0.6, 0.9)
        ),
        replace(base, axis="folds", label="time folds", folds=Folds.TIME),
        *(
            replace(base, axis="folds", label=f"time folds, {n} days", n_days=n, folds=Folds.TIME)
            for n in (1095, 1460)
        ),
    ]
    return [
        *sweeps,
        *(replace(c, promo_control=False) for c in sweeps),
        *(
            replace(
                base,
                axis="autocorrelation x folds",
                label=f"rho {rho:g}, time folds",
                price_autocorrelation=rho,
                demand_autocorrelation=rho,
                folds=Folds.TIME,
            )
            for rho in (0.3, 0.6, 0.9)
        ),
        replace(
            base, axis="autocorrelation", label="rho 0.9 on demand only", demand_autocorrelation=0.9
        ),
    ]


def run_replicate(condition: Condition, seed: int, n_repeats: int = 3) -> Replicate:
    controls = ("promo",) if condition.promo_control else ()
    panel = prepare(simulate(condition.config(seed)).transactions, Schema(controls=controls))
    options = EstimateOptions(folds=condition.folds, n_repeats=n_repeats, confidence=CONFIDENCE)
    (item,) = estimate(panel, options)
    if item.result is None:
        raise RuntimeError(f"{condition.name}, seed {seed}: {item.error}")
    result = item.result
    covered = result.ci_low <= TRUE_ELASTICITY <= result.ci_high
    return Replicate(seed, result.elasticity, result.std_error, covered)


def wilson_interval(successes: int, trials: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    rate = successes / trials
    denominator = 1 + z**2 / trials
    centre = (rate + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def summarize(condition: Condition, replicates: list[Replicate]) -> Summary:
    estimates = np.array([r.elasticity for r in replicates])
    errors = np.array([r.std_error for r in replicates])
    covered = sum(r.covered for r in replicates)
    n = len(replicates)
    low, high = wilson_interval(covered, n)
    sd = float(estimates.std(ddof=1)) if n > 1 else 0.0
    within = np.abs(estimates - TRUE_ELASTICITY) <= Z * sd
    return Summary(
        condition=condition.name,
        replicates=n,
        covered=covered,
        coverage=covered / n,
        coverage_low=low,
        coverage_high=high,
        bias=float(estimates.mean() - TRUE_ELASTICITY),
        bias_std_error=sd / np.sqrt(n),
        empirical_sd=sd,
        mean_std_error=float(errors.mean()),
        se_ratio=float(errors.mean()) / sd if sd > 0 else float("nan"),
        oracle_coverage=float(within.mean()),
    )


Mapper = Callable[
    [Callable[[Condition, int], Replicate], Iterable[Condition], Iterable[int]], Iterable[Replicate]
]


def study(
    plan: list[tuple[Condition, int]], mapper: Mapper = map
) -> list[tuple[Summary, list[Replicate]]]:
    """Run ``replicates`` seeds (0, 1, ...) of each condition and summarize each one."""
    jobs = [(condition, seed) for condition, count in plan for seed in range(count)]
    results = list(mapper(run_replicate, [c for c, _ in jobs], [s for _, s in jobs]))
    summaries = []
    start = 0
    for condition, count in plan:
        replicates = results[start : start + count]
        start += count
        summaries.append((summarize(condition, replicates), replicates))
    return summaries


def markdown(summaries: list[Summary]) -> str:
    lines = [
        "| Condition | Coverage | Wilson 95% | Covered / runs | Bias | SE / SD "
        "| Coverage with true SD |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.condition} | {s.coverage:.1%} | {s.coverage_low:.1%} to {s.coverage_high:.1%} "
            f"| {s.covered} / {s.replicates} | {s.bias:+.3f} ± {s.bias_std_error:.3f} "
            f"| {s.se_ratio:.2f} | {s.oracle_coverage:.1%} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=150)
    parser.add_argument("--baseline-replicates", type=int, default=600)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=Path("docs/coverage"))
    args = parser.parse_args()

    plan = [
        (c, args.baseline_replicates if c.axis == "baseline" else args.replicates)
        for c in conditions()
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = study(plan, lambda f, c, s: pool.map(f, c, s, chunksize=8))
    elapsed = time.perf_counter() - started

    summaries = [summary for summary, _ in results]
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "elastica": version("elastica"),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}, {args.workers} workers",
        "seconds": round(elapsed, 1),
        "true_elasticity": TRUE_ELASTICITY,
        "confidence": CONFIDENCE,
        "estimator": "estimate() defaults: HistGradientBoosting, 5 folds, 3 repeats",
        "conditions": [
            {
                "condition": asdict(condition) | {"folds": condition.folds.value},
                "summary": asdict(summary),
                "replicates": [asdict(r) for r in replicates],
            }
            for (condition, _), (summary, replicates) in zip(plan, results, strict=True)
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=1) + "\n")
    header = (
        f"Nominal {CONFIDENCE:.0%} intervals, true elasticity {TRUE_ELASTICITY}. "
        f"Generated by `scripts/coverage_study.py` in {elapsed / 60:.1f} min "
        f"({report['machine']}).\n\n"
    )
    (args.out / "results.md").write_text(header + markdown(summaries))
    print(markdown(summaries))
    print(f"{len(summaries)} conditions in {elapsed / 60:.1f} min; wrote {args.out}")


if __name__ == "__main__":
    main()
