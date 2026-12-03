# LC-015B · Fixed SHB official ablation

**COMPLETE / READY_FOR_REVIEW**. Execution commit b0e56f2d1c59fcc92f438e2529b16d20770ba621. Native exit status 0.

| Model | Original MAE | Original RMSE | Cleaned local nAP | Cleaned GAME(0) | GAME(1) | GAME(2) | GAME(3) | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 22.772 | 30.379 | 0.347588 | 22.921 | 27.959 | 35.813 | 48.035 | 1596614 |
| M1 | 23.092 | 31.511 | 0.350568 | 23.165 | 28.215 | 36.025 | 47.734 | 1596614 |
| M2 | 22.940 | 31.823 | 0.351144 | 23.051 | 27.924 | 36.133 | 47.601 | 1598918 |
| M3 | 23.775 | 32.120 | 0.352801 | 23.911 | 29.266 | 36.646 | 48.146 | 1599706 |
| M4 | 21.013 | 29.107 | 0.353881 | 21.130 | 26.889 | 34.351 | 45.991 | 1599706 |
| U | 19.905 | 27.004 | 0.354199 | 20.016 | 25.016 | 32.592 | 44.579 | 2931206 |

The original 316-image table retains 39,208 GT for counting. Spatial GAME(1–3) uses the cleaned 39,121 GT only. M0–M3 were scored once using frozen E40 EMA. M4 and U use sealed LC-012A predictions. This SHB cohort served as a selection benchmark. The SHA official set remains sealed.

Pareto prefixes: M4.
No prefix beats U on all three E40 point estimates.
Fixed prefix proposed for owner review: M4. Prioritize Pareto prefixes that lower both count errors and preserve AP versus all simpler prefixes; within that set (or if a trade-off is unavoidable), order by MAE, RMSE, and parameters. Point estimates propose a fixed architecture for owner review; no automatic promotion.

| Contrast | Metric | Difference | 95% paired CI |
|---|---|---:|---:|
| M1-M0 | official_mae | 0.31962 | [-1.01653, 1.74059] |
| M1-M0 | official_rmse | 1.13283 | [-0.70851, 3.16059] |
| M1-M0 | local_nap | 0.00298022 | [0.000194049, 0.00550107] |
| M2-M1 | official_mae | -0.151899 | [-0.987342, 0.693196] |
| M2-M1 | official_rmse | 0.311089 | [-0.667097, 1.39344] |
| M2-M1 | local_nap | 0.000575956 | [-0.00123747, 0.00242162] |
| M3-M2 | official_mae | 0.835443 | [-0.316535, 1.9462] |
| M3-M2 | official_rmse | 0.297734 | [-1.4926, 1.95312] |
| M3-M2 | local_nap | 0.00165764 | [-0.000712806, 0.00400431] |
| M4-M3 | official_mae | -2.76266 | [-3.614, -1.86392] |
| M4-M3 | official_rmse | -3.01375 | [-4.18997, -1.78174] |
| M4-M3 | local_nap | 0.00107976 | [-0.000569443, 0.00276105] |
| M0-U | official_mae | 2.86709 | [1.43347, 4.31661] |
| M0-U | official_rmse | 3.37429 | [1.16208, 5.45489] |
| M0-U | local_nap | -0.00661134 | [-0.00961934, -0.00373564] |
| M1-U | official_mae | 3.18671 | [1.84153, 4.56021] |
| M1-U | official_rmse | 4.50711 | [2.7294, 6.36518] |
| M1-U | local_nap | -0.00363112 | [-0.00650088, -0.000886884] |
| M2-U | official_mae | 3.03481 | [1.70237, 4.49699] |
| M2-U | official_rmse | 4.8182 | [3.07022, 6.62876] |
| M2-U | local_nap | -0.00305517 | [-0.00591152, -0.000150731] |
| M3-U | official_mae | 3.87025 | [2.46503, 5.35127] |
| M3-U | official_rmse | 5.11594 | [2.91571, 7.35395] |
| M3-U | local_nap | -0.00139752 | [-0.00429792, 0.00129159] |
| M4-U | official_mae | 1.10759 | [-0.297627, 2.43679] |
| M4-U | official_rmse | 2.10219 | [0.214122, 4.18147] |
| M4-U | local_nap | -0.000317761 | [-0.00326464, 0.00237374] |

Intervals are conditional on the selected SHB cohort and a single seed. Intervals crossing zero leave the associated differences inconclusive. No new architecture or SHA run was selected automatically.

[Official metrics and density tables](results/official_metrics.csv) · [Paired contrasts](results/paired_bootstrap.csv) · [Internal E40 and late means](results/internal_e40_e36_40.csv)

[Archive hashes](results/evidence.json) · [Raw log](results/execution.log.gz) · [Frozen protocol](protocol.md)
