# ITT (Tier 3) - khong dedup

Toan bo bai gold; F3 thieu bang chung bi xep cuoi, baseline giu gia tri that. AUC gop theo (venue, nam). S_window chi tinh nam <= 2020.

| score | pool | n | pooled_AUC |
|---|---|---|---|
| S_seminal_cohort | global | 12979 | 0.587 |
| S_seminal | global | 12979 | 0.576 |
| indeg | global | 12979 | 0.589 |
| pagerank | global | 12979 | 0.591 |
| S_window | window | 9645 | 0.577 |
| indeg_W | window | 9645 | 0.587 |
| indeg | window | 9645 | 0.587 |
| pagerank | window | 9645 | 0.589 |

Delta = AUC(F3) - AUC(baseline), bootstrap chung mau:

| f3 | baseline | n | delta | lo | hi | p |
|---|---|---|---|---|---|---|
| S_seminal_cohort | indeg | 12979 | -0.002 | -0.006 | 0.003 | 0.464 |
| S_seminal_cohort | pagerank | 12979 | -0.004 | -0.009 | 0.001 | 0.124 |
| S_seminal | indeg | 12979 | -0.013 | -0.018 | -0.008 | 0.001 |
| S_seminal | pagerank | 12979 | -0.015 | -0.021 | -0.010 | 0.001 |
| S_window | indeg_W | 9645 | -0.010 | -0.015 | -0.004 | 0.001 |
| S_window | pagerank | 9645 | -0.012 | -0.018 | -0.006 | 0.001 |
