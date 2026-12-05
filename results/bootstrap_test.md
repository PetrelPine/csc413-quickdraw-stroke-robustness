# Paired bootstrap on 5000 test drawings

Difference A - B in percentage points, averaged over seeds and mask replicates.
95% percentile intervals from 10,000 resamples of the original drawings.

| Metric | q | A | B | A - B | 95% interval |
|---|---:|---|---|---:|---:|
| clean/accuracy | - | boundary | ordinary | +1.01 | [+0.53, +1.50] |
| clean/accuracy | - | boundary | duplication | +0.07 | [-0.41, +0.53] |
| F/accuracy | 0.10 | boundary | duplication | +5.33 | [+4.84, +5.82] |
| F/accuracy | 0.25 | boundary | duplication | +17.84 | [+17.09, +18.57] |
| F/accuracy | 0.50 | boundary | duplication | +40.46 | [+39.44, +41.46] |
| F/accuracy | 1.00 | boundary | duplication | +62.29 | [+61.13, +63.46] |
| F/accuracy | 0.10 | boundary | ordinary | +7.32 | [+6.80, +7.86] |
| F/accuracy | 0.25 | boundary | ordinary | +22.04 | [+21.23, +22.84] |
| F/accuracy | 0.50 | boundary | ordinary | +43.45 | [+42.42, +44.48] |
| F/accuracy | 1.00 | boundary | ordinary | +61.34 | [+60.13, +62.53] |
| F/accuracy | 0.10 | boundary | canonical | +0.67 | [+0.19, +1.13] |
| F/accuracy | 0.25 | boundary | canonical | +0.27 | [-0.20, +0.73] |
| F/accuracy | 0.50 | boundary | canonical | -0.45 | [-0.93, +0.03] |
| F/accuracy | 1.00 | boundary | canonical | -2.61 | [-3.15, -2.04] |
| D/accuracy | 0.10 | boundary | duplication | -0.69 | [-1.15, -0.25] |
| D/accuracy | 0.25 | boundary | duplication | -2.54 | [-3.01, -2.07] |
| D/accuracy | 0.50 | boundary | duplication | -8.41 | [-9.05, -7.76] |
| D/accuracy | 1.00 | boundary | duplication | -25.88 | [-26.90, -24.84] |
| B | 0.10 | boundary | duplication | -7.33 | [-7.75, -6.91] |
| B | 0.25 | boundary | duplication | -18.51 | [-19.19, -17.81] |
| B | 0.50 | boundary | duplication | -34.12 | [-35.08, -33.17] |
| B | 1.00 | boundary | duplication | -32.38 | [-33.64, -31.15] |
