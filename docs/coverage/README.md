# Do elastica's 95 % intervals cover 95 %?

A Monte Carlo study of how often the confidence interval of `estimate()` contains the true elasticity on simulated data. Raw results, one row per replicate: [`results.json`](results.json). Full table: [`results.md`](results.md). Script: [`scripts/coverage_study.py`](../../scripts/coverage_study.py).

Reproduce it (about 19 minutes on a 10-core Apple M4):

```bash
uv run python scripts/coverage_study.py
```

## Method

- One product per replicate, true elasticity −1.8, `elastica.simulate` with its default settings unless the condition changes one. Replicate *r* uses simulation seed *r* in every condition, so two conditions differ only in the setting they change.
- The estimator is `estimate()` with its defaults: gradient boosting, 5 folds, 3 repeats, 95 % confidence. Calendar features are always included; the `promo` column is passed as a control or left out.
- The baseline is 730 days, the default confounding, independent noise and random folds. Every other condition changes one of these, and each is run with and without the `promo` control. Two conditions change two settings: autocorrelation together with time folds, and autocorrelation on the demand noise only.
- *Confounding ×k* multiplies how strongly season and the sales peaks move both price and demand (×0 removes them). *Rho* is the AR(1) coefficient of the daily price and demand noise (`price_autocorrelation`, `demand_autocorrelation`).
- 600 replicates for the baseline, 150 for every other condition. The error bar on each coverage rate is the Wilson 95 % interval.
- *SE / SD* is the average reported standard error divided by the standard deviation of the estimates across replicates. Below 1, the intervals are too narrow for the actual spread. *Coverage with true SD* keeps each estimate but replaces its standard error with that spread. If that column is also far from 95 %, the problem is the centre of the interval (bias), not its width.

## Results with the `promo` control

| Condition | Coverage | Wilson 95 % | Covered / runs | Bias | SE / SD | Coverage with true SD |
|---|---|---|---|---|---|---|
| **Baseline** (730 days) | **84.0 %** | 80.9 % to 86.7 % | 504 / 600 | +0.091 ± 0.004 | 0.99 | 85.8 % |
| 365 days | 79.3 % | 72.2 % to 85.0 % | 119 / 150 | +0.145 ± 0.012 | 0.93 | 82.0 % |
| 1460 days | 86.0 % | 79.5 % to 90.7 % | 129 / 150 | +0.071 ± 0.006 | 0.98 | 86.0 % |
| Confounding ×0 | 86.0 % | 79.5 % to 90.7 % | 129 / 150 | +0.025 ± 0.010 | 0.81 | 95.3 % |
| Confounding ×0.5 | 94.7 % | 89.8 % to 97.3 % | 142 / 150 | +0.034 ± 0.008 | 0.98 | 95.3 % |
| Confounding ×2 | 34.7 % | 27.5 % to 42.6 % | 52 / 150 | +0.263 ± 0.009 | 1.10 | 26.0 % |
| Confounding ×1 without the sales peaks | 89.3 % | 83.4 % to 93.3 % | 134 / 150 | +0.021 ± 0.009 | 0.88 | 94.7 % |
| Rho 0.3 | 80.0 % | 72.9 % to 85.6 % | 120 / 150 | +0.117 ± 0.009 | 0.92 | 82.7 % |
| Rho 0.6 | 73.3 % | 65.7 % to 79.8 % | 110 / 150 | +0.149 ± 0.011 | 0.86 | 80.0 % |
| Rho 0.9 | 43.3 % | 35.7 % to 51.3 % | 65 / 150 | +0.357 ± 0.014 | 1.00 | 42.7 % |
| Rho 0.9 on demand noise only | 76.0 % | 68.6 % to 82.1 % | 114 / 150 | +0.103 ± 0.006 | 1.04 | 72.7 % |
| Time folds, 730 days | 4.7 % | 2.3 % to 9.3 % | 7 / 150 | +0.454 ± 0.012 | 0.70 | 14.7 % |
| Time folds, 1095 days | 61.3 % | 53.3 % to 68.8 % | 92 / 150 | +0.116 ± 0.008 | 0.81 | 79.3 % |
| Time folds, 1460 days | 61.3 % | 53.3 % to 68.8 % | 92 / 150 | +0.111 ± 0.007 | 0.80 | 72.0 % |
| Time folds, rho 0.3 | 8.0 % | 4.6 % to 13.5 % | 12 / 150 | +0.448 ± 0.014 | 0.61 | 23.3 % |
| Time folds, rho 0.6 | 11.3 % | 7.2 % to 17.4 % | 17 / 150 | +0.447 ± 0.017 | 0.46 | 46.7 % |
| Time folds, rho 0.9 | 13.3 % | 8.8 % to 19.7 % | 20 / 150 | +0.508 ± 0.029 | 0.28 | 73.3 % |

Bias is the mean estimate minus the truth, with its Monte Carlo standard error. Positive means toward zero, since the truth is −1.8.

## Results without the `promo` control

Leaving out `promo` omits a confounder: promotions cut the price and raise demand on the same days. Coverage is 0 % to 4 % in every condition except one, and the estimates are biased away from zero by about 0.5:

| Condition | Coverage | Wilson 95 % | Covered / runs | Bias |
|---|---|---|---|---|
| Baseline (730 days) | 0.0 % | 0.0 % to 0.6 % | 0 / 600 | −0.548 ± 0.004 |
| 365 days | 4.0 % | 1.8 % to 8.5 % | 6 / 150 | −0.503 ± 0.011 |
| Rho 0.9 | 0.0 % | 0.0 % to 2.5 % | 0 / 150 | −1.030 ± 0.008 |
| Time folds, 730 days | 34.0 % | 26.9 % to 41.9 % | 51 / 150 | −0.222 ± 0.011 |

The other conditions without `promo` are in [`results.md`](results.md). The time-fold result is not better identification. Its own bias toward zero (+0.454 with `promo`) partly cancels the omitted-promo bias away from zero.

## Findings

1. **Nominal 95 % coverage was 84.0 % (Wilson 80.9 % to 86.7 %, 504 of 600) under the default simulation with the `promo` control.** The shortfall is not Monte Carlo noise: the whole error bar is below 95 %. An earlier quick check of 106 of 120 (88 %) is within the same range.
2. **The cause in the baseline is bias, not the width of the interval.** The reported standard errors match the spread of the estimates (SE / SD 0.99), but the estimates sit 0.091 toward zero, about 0.9 of their standard deviation. With the true spread instead of the reported one, coverage would still be 85.8 %. More data shrinks the bias slowly (+0.145 at 365 days, +0.071 at 1460 days). The intervals shrink too, so coverage stays between 79 % and 86 %.
3. **Coverage depends on how strong the confounding is.** At half the default strength coverage is 94.7 %. At twice the strength it is 34.7 %, with a bias of +0.263. Removing only the sales peaks gives 89.3 %. Removing all confounding gives 86 %, but for another reason: the bias is small (+0.025) and the intervals are too narrow (SE / SD 0.81).
4. **Autocorrelated noise lowers coverage, mostly through bias.** Coverage is 80.0 %, 73.3 % and 43.3 % at rho 0.3, 0.6 and 0.9, and SE / SD stays between 0.86 and 1.00. With autocorrelation on the demand noise only (rho 0.9), coverage is 76.0 % and the standard errors are still right (SE / SD 1.04).
5. **Time-blocked folds cover far less than random folds in every condition measured.** At 730 days coverage is 4.7 %, with a bias of +0.454. With three or four years of data it is 61.3 %. Here the intervals are also too narrow (SE / SD 0.70 to 0.81), and with autocorrelated noise SE / SD falls to 0.28.
6. **Without the `promo` control, no interval is trustworthy.** Coverage is 0 % to 4 % except with time folds (34 %), and the bias is about −0.55. This is the identification assumption failing, not the inference: a confounder that is not in the data cannot be corrected for.

## Limits

- Simulated data from elastica's own generator, a single true elasticity (−1.8) and one product per replicate. Real data may have more or less confounding than any of these conditions.
- 150 replicates per condition give error bars of about ±6 points near 80 % coverage. Treat differences smaller than that between conditions as unresolved.
- Only one setting changes at a time, plus the few combinations listed. Interactions beyond those were not measured.
