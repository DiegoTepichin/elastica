# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `SimulationConfig.price_autocorrelation` and `demand_autocorrelation`: optional AR(1) noise in the simulated price and demand. Both default to 0, which generates the same data as before.
- `scripts/coverage_study.py`: a Monte Carlo study of how often the 95 % confidence interval contains the true elasticity, across sample size, confounding strength, autocorrelated noise, random or time folds, and with or without a control. Results are in `docs/coverage/`.

### Fixed

- The README (EN / ES) no longer says that time-blocked folds are more conservative: with the `promo` control, the coverage study found that they covered the truth less often than random folds. It also corrects the claims that coverage without the sales peaks is 19 of 20 runs (89 % in the study) and that the peaks alone explain the shortfall from 95 %.

## [1.0.1] - 2026-11-27

### Fixed

- Rows with a missing date were silently left out of the estimate; they are now an error.
- Infinite values, missing numeric controls and negative costs are rejected with the column name.
- `n_folds` below 2, `n_repeats` below 1 and a confidence outside (0, 1) are rejected. They used to produce empty results or zero-width intervals.
- `recommend` rejects a negative or non-finite unit cost, and an empty simulation is an error.
- The CLI prints one line, not a traceback, for a directory as input or an output it cannot write, and explains a malformed `--band`.

## [1.0.0] - 2026-10-26

First public release.

### Added

- Double machine learning estimator for the partially linear model with cross-fitting (random or time-blocked folds), repeated splits, orthogonal-score standard errors, naive and linear-OLS benchmarks and identification diagnostics.
- Transaction loading with column mapping, validation, aggregation to day / week / month and calendar features.
- Per-product and pooled (fixed effects) estimation.
- Price recommendations: Lerner rule, guard band around the current price, price range from the confidence interval, expected quantity / revenue / profit change, plain-language warnings.
- Synthetic data generator with known elasticities and non-linear confounding.
- `elastica` CLI with `simulate`, `estimate` and `price`.
- Reproducible benchmark (`examples/benchmark.py`).

[Unreleased]: https://github.com/DiegoTepichin/elastica/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/DiegoTepichin/elastica/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/DiegoTepichin/elastica/releases/tag/v1.0.0
