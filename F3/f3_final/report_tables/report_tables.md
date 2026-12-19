# F3 Final Report Tables

- Total nodes: 408596 | Corpus: 130855 | Outside: 277741 | Eligible global: 43484 | Eligible window: 21972
- Cohort levels (corpus eligible): {'year_x_cluster': 42726, 'year_only': 758}
- Quadrants (corpus eligible, threshold 0.9): {'regular': 42459, 'classic_by_age': 406, 'foundational_both': 330, 'cohort_star': 289}

## Metric Summary (Corpus Eligible)
           metric     n     mean   median       p90       p99        max  rho_year
            indeg 43484  43.6084  16.0000   78.0000  438.0000 20013.0000   -0.1593
         pagerank 43484   0.0000   0.0000    0.0000    0.0000     0.0012   -0.3884
        hits_auth 43484   0.0006   0.0002    0.0011    0.0075     0.4709    0.0590
            kcore 43484  32.8915  35.0000   44.0000   45.0000    45.0000    0.3049
     breadth_disp 43484   0.5899   0.5879    0.7133    0.7956     0.9390   -0.1048
  breadth_entropy 43479   0.3704   0.3727    0.5965    0.7682     0.9615   -0.0734
breadth_nclusters 43484   5.4598   5.0000   10.0000   18.0000    20.0000   -0.1287
        longevity 43484   4.5983   4.0000    8.0000   12.0000    15.0000   -0.8476
    desc_2hop_all 43484 612.3035 135.0000 1216.7000 8583.4400 71200.0000   -0.3884
        desc_core 43484  57.2780   8.0000  137.0000  820.1700  4306.0000   -0.0918
  credit_evidence 43484   1.3069   0.5256    2.6425   12.6814   249.3818   -0.3176
      credit_frac 43484   1.2099   0.3907    2.1194   12.9161   621.4810   -0.3648
          indeg_W 43484  33.8777  13.0000   64.0000  324.0000  8729.0000   -0.0163
   strong_indeg_W 43484   5.0793   2.0000   12.0000   42.0000   374.0000    0.0514
      longevity_W 43484   0.7280   0.8000    1.0000    1.0000     1.0000   -0.6078
        breadth_W 43484   0.5813   0.5799    0.7007    0.7823     0.9270   -0.0844
      desc_core_W 43484  45.9108   7.0000  110.0000  630.0000  3796.0000   -0.0167
      A_authority 43484   0.5000   0.4795    0.8637    0.9783     0.9884   -0.0468
     F_foundation 43484   0.5000   0.4875    0.7358    0.9144     0.9967   -0.5863
        S_seminal 43484   0.5000   0.4826    0.7669    0.9237     0.9925   -0.2864
 S_seminal_cohort 43484   0.5028   0.4922    0.7747    0.9155     0.9940    0.0014
         S_window 21972   0.5000   0.4962    0.7684    0.9002     0.9454    0.1083

> **Note (cached snapshot warning):** Prior to the fix in `scripts/export_report_tables.py`, the `*_W` rows (`indeg_W`, `strong_indeg_W`, `longevity_W`, `breadth_W`, `desc_core_W`, `n=43484`) were computed over the global eligible pool including 2021–2023 papers with incomplete 5-year windows. Do **not** cite `rho_year` from those five cached rows (e.g., `longevity_W = -0.6078`). Only `S_window` (`n=21972`, `rho_year = +0.1083`) is evaluated on the valid window-eligible pool.

## Spearman Matrix (7 Core Metrics)
               indeg  pagerank  hits_auth   kcore  breadth_disp  longevity  desc_core
indeg         1.0000    0.9335     0.8131  0.5384       -0.0113     0.4746     0.6505
pagerank      0.9335    1.0000     0.6960  0.3792        0.0239     0.6066     0.6125
hits_auth     0.8131    0.6960     1.0000  0.7676        0.0747     0.2208     0.5881
kcore         0.5384    0.3792     0.7676  1.0000       -0.0390    -0.0791     0.5192
breadth_disp -0.0113    0.0239     0.0747 -0.0390        1.0000     0.0725    -0.2374
longevity     0.4746    0.6066     0.2208 -0.0791        0.0725     1.0000     0.2771
desc_core     0.6505    0.6125     0.5881  0.5192       -0.2374     0.2771     1.0000

## F3 Scores vs Citation Baselines (Spearman; median within year / within year x cluster cohort)
        f3_score baseline     n  rho_pooled  rho_year_median  rho_cohort_median  cohort_q25  cohort_q75  n_cohorts
       S_seminal    indeg 43484       0.913            0.933              0.931       0.908       0.943        220
       S_seminal pagerank 43484       0.889            0.910              0.908       0.872       0.928        220
       S_seminal  indeg_W 43484       0.862            0.877              0.894       0.851       0.925        220
S_seminal_cohort    indeg 43484       0.856            0.898              0.934       0.907       0.947        220
S_seminal_cohort pagerank 43484       0.780            0.869              0.907       0.871       0.931        220
S_seminal_cohort  indeg_W 43484       0.811            0.821              0.896       0.851       0.932        220
        S_window    indeg 21972       0.864            0.859              0.864       0.806       0.894        145
        S_window pagerank 21972       0.782            0.836              0.836       0.774       0.877        145
        S_window  indeg_W 21972       0.907            0.903              0.892       0.865       0.909        145
     A_authority    indeg 43484       0.938            0.954              0.969       0.957       0.975        220
     A_authority pagerank 43484       0.856            0.949              0.953       0.933       0.965        220
     A_authority  indeg_W 43484       0.927            0.921              0.940       0.888       0.966        220
    F_foundation    indeg 43484       0.614            0.734              0.708       0.608       0.768        220
    F_foundation pagerank 43484       0.688            0.685              0.679       0.577       0.744        220
    F_foundation  indeg_W 43484       0.520            0.661              0.680       0.572       0.743        220