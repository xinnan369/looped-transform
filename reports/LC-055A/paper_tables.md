# LC-055A: single-seed development screen

Technical disposition: **READY_FOR_REVIEW**. All estimates use seed 42. The accuracy gate is separate from technical completion.

| Data | Inference | Cell | MAE | RMSE | Bias | NAE (>0) | GAME3 |
|---|---|---|---:|---:|---:|---:|---:|
| SHA | native512 | BJ-P | 72.7735 | 119.4784 | -15.0733 | 0.1943 | 124.9917 |
| SHA | native512 | BJ-PL | 73.1625 | 118.2827 | -5.6201 | 0.2043 | 126.2711 |
| SHA | native512 | BJ-PG | 72.1051 | 117.8307 | -16.0135 | 0.1914 | 123.6198 |
| SHA | native512 | BJ-PLG | 72.0275 | 116.8064 | -9.4488 | 0.1968 | 123.9245 |
| SHA | native512 | UJ-P | 73.5557 | 115.8438 | -11.0961 | 0.1940 | 124.1093 |
| SHA | adaptive | BJ-P | 71.0332 | 112.5343 | -4.7622 | 0.1956 | 124.0518 |
| SHA | adaptive | BJ-PL | 72.1587 | 114.5757 | 1.4583 | 0.2048 | 125.6309 |
| SHA | adaptive | BJ-PG | 70.0219 | 112.1937 | -9.1352 | 0.1907 | 122.4507 |
| SHA | adaptive | BJ-PLG | 71.1590 | 112.9446 | -1.4138 | 0.1975 | 123.3856 |
| SHA | adaptive | UJ-P | 71.9794 | 114.3730 | -6.7913 | 0.1913 | 123.4575 |
| SHB | native512 | BJ-P | 10.5338 | 20.4267 | -5.6820 | 0.0785 | 33.1492 |
| SHB | native512 | BJ-PL | 10.8463 | 20.9159 | -6.8095 | 0.0778 | 31.3478 |
| SHB | native512 | BJ-PG | 10.1311 | 19.1786 | -5.0968 | 0.0771 | 32.0195 |
| SHB | native512 | BJ-PLG | 10.6627 | 20.9407 | -6.7482 | 0.0759 | 30.5683 |
| SHB | native512 | UJ-P | 11.4226 | 22.2590 | -7.2573 | 0.0837 | 34.0910 |
| SHB | adaptive | BJ-P | 8.8465 | 13.9550 | -0.5302 | 0.0768 | 32.1049 |
| SHB | adaptive | BJ-PL | 8.7007 | 13.5990 | -1.9792 | 0.0752 | 30.0981 |
| SHB | adaptive | BJ-PG | 8.6010 | 13.6895 | 0.1481 | 0.0753 | 31.1181 |
| SHB | adaptive | BJ-PLG | 8.5810 | 13.5024 | -0.8305 | 0.0733 | 29.3013 |
| SHB | adaptive | UJ-P | 8.7216 | 13.4499 | -1.0880 | 0.0793 | 32.5980 |
| NWPU | native512 | BJ-P | 100.0355 | 481.0922 | -85.8985 | 0.2270 | 128.5867 |
| NWPU | native512 | BJ-PL | 76.1766 | 412.5801 | -42.9857 | 0.1931 | 109.6586 |
| NWPU | native512 | BJ-PG | 95.3175 | 473.2604 | -79.9450 | 0.2237 | 125.4102 |
| NWPU | native512 | BJ-PLG | 75.2960 | 360.6945 | -49.3895 | 0.1955 | 107.6868 |
| NWPU | native512 | UJ-P | 85.8590 | 449.0845 | -66.7573 | 0.2084 | 116.4396 |
| NWPU | adaptive | BJ-P | 100.0324 | 481.0922 | -85.9016 | 0.2270 | 128.5836 |
| NWPU | adaptive | BJ-PL | 76.1495 | 412.5796 | -43.0128 | 0.1931 | 109.6316 |
| NWPU | adaptive | BJ-PG | 95.3078 | 473.2603 | -79.9547 | 0.2237 | 125.4005 |
| NWPU | adaptive | BJ-PLG | 75.2742 | 360.6941 | -49.4112 | 0.1955 | 107.6651 |
| NWPU | adaptive | UJ-P | 85.8537 | 449.0845 | -66.7626 | 0.2084 | 116.4343 |

## Registered native512 screen

- BJ-PL: 0 passing domains out of 3 covered; cross-domain screen: does not pass.
- BJ-PG: 1 passing domains out of 3 covered; cross-domain screen: does not pass.
- BJ-PLG: 0 passing domains out of 3 covered; cross-domain screen: does not pass.

## Interpretation

Results are per-domain, seed-42 development screens rather than multi-seed evidence. Native512 is primary; adaptive is secondary. NWPU has only six 1024 triggers, all empty; unchanged rows are exact same-run reuse, not independent samples. Historical UJ-P is context, not a sharing ablation. BJ-L uses fixed point supervision; BJ-R includes a density prior. No claims on the hidden test or across arbitrary backbones.

See paired.csv (including the interaction), fusion.csv, strata.csv, nwpu.csv and gates.csv. Partial or blocked cells are never substituted. No accuracy-triggered retraining, paper replacement or automatic merge.
