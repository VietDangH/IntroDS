# F3 vs baseline - so sanh ghep cap (delta > 0: F3 tot hon)

| Tier | F3 | Baseline | n | Delta [95% CI] | Win / Loss | p | p_Holm | Don vi |
|---|---|---|---:|---|---|---:|---:|---|
| T1 | S_seminal_cohort | indeg | 46 | -0.52 [-1.36, +0.17] | 0.28 / 0.39 | 0.367 | 1 | pct-pts |
| T1 | S_seminal_cohort | pagerank | 46 | +0.21 [-0.54, +0.92] | 0.35 / 0.35 | 0.438 | 1 | pct-pts |
| T1 | S_seminal | indeg | 46 | +0.08 [-0.51, +0.68] | 0.52 / 0.48 | 0.793 | 1 | pct-pts |
| T1 | S_seminal | pagerank | 46 | -0.56 [-1.12, -0.08] | 0.41 / 0.59 | 0.0448 | 0.179 | pct-pts |
| T1 | S_window | indeg | 46 | -9.93 [-13.81, -6.49] | 0.09 / 0.89 | 2.73e-07 | 1.64e-06 | pct-pts |
| T1 | S_window | pagerank | 46 | -10.64 [-14.66, -6.98] | 0.07 / 0.93 | 1.22e-10 | 8.57e-10 | pct-pts |
| T1 | S_window | indeg_W | 46 | -3.70 [-6.59, -1.06] | 0.33 / 0.67 | 0.00355 | 0.0177 | pct-pts |
| T2 | S_seminal_cohort | indeg | 119 | -1.94 [-3.37, -0.54] | 0.36 / 0.55 | 0.00671 | 0.0335 | pct-pts |
| T2 | S_seminal_cohort | pagerank | 119 | -1.47 [-3.16, +0.20] | 0.36 / 0.55 | 0.0292 | 0.117 | pct-pts |
| T2 | S_seminal | indeg | 119 | -3.42 [-5.12, -1.79] | 0.33 / 0.64 | 6.25e-05 | 0.000437 | pct-pts |
| T2 | S_seminal | pagerank | 119 | -3.21 [-5.07, -1.40] | 0.37 / 0.61 | 0.00163 | 0.00977 | pct-pts |
| T2 | S_window | indeg | 92 | -3.51 [-6.46, -0.71] | 0.42 / 0.58 | 0.0357 | 0.117 | pct-pts |
| T2 | S_window | pagerank | 92 | -2.47 [-5.42, +0.34] | 0.42 / 0.55 | 0.104 | 0.172 | pct-pts |
| T2 | S_window | indeg_W | 92 | -2.53 [-5.18, +0.13] | 0.40 / 0.59 | 0.0858 | 0.172 | pct-pts |
| T3 | S_seminal_cohort | indeg | 10062 | +0.001 [-0.006, +0.008] | - | 0.8 | 1 | AUC |
| T3 | S_seminal_cohort | pagerank | 10062 | -0.001 [-0.008, +0.006] | - | 0.742 | 1 | AUC |
| T3 | S_seminal | indeg | 10062 | -0.017 [-0.024, -0.011] | - | 0.000999 | 0.00699 | AUC |
| T3 | S_seminal | pagerank | 10062 | -0.019 [-0.027, -0.012] | - | 0.000999 | 0.00699 | AUC |
| T3 | S_window | indeg | 7569 | -0.014 [-0.021, -0.007] | - | 0.000999 | 0.00699 | AUC |
| T3 | S_window | pagerank | 7569 | -0.016 [-0.024, -0.007] | - | 0.000999 | 0.00699 | AUC |
| T3 | S_window | indeg_W | 7569 | -0.014 [-0.021, -0.006] | - | 0.002 | 0.00699 | AUC |