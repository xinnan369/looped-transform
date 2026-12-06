# LC-037A · READY_FOR_REVIEW

## SHA-182 pruning parity

Real density map bitwise equality across all images: **True**. Max map error 0, owned-cell error 0, and count error 0. The frozen tolerances passed.
Max full-dual count drift versus its historical scores was 0. Historical scores remain the source for the paper tables.

## Fixed K4 readouts

| Dataset | N | Midpoint MAE | Final MAE | Midpoint RMSE | Final RMSE | Images improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA | 182 | 75.4387 | 73.4675 | 123.1223 | 123.2790 | 61.5% |
| SHB | 316 | 13.7852 | 12.5116 | 26.6621 | 24.1448 | 67.7% |
| NWPU | 500 | 110.6769 | 107.8844 | 562.7125 | 552.7411 | 59.0% |

The midpoint is a readout after two iterations of the trained K4 schedule. The same fixed-K4 forward returns both maps, so this comparison does not measure early-exit latency or a separately trained K2 model.

## Synthetic batch-one 512×512 timing

Each model and precision has three interleaved repeats with 20 warm-up and 100 timed forwards per repeat. CUDA events measure the model forward. Native-image timing is a distinct workload. Nominal dense FLOPs count two per MAC for conv, linear and attention, with normalization, gates, elementwise ops and memory traffic excluded.

| Model | Precision | Median ms | P95 ms | Repeat median range ms |
| --- | --- | ---: | ---: | --- |
| BJ-full | bf16 | 6.010 | 10.355 | 5.996–6.019 |
| BJ-full | fp32 | 6.897 | 10.065 | 6.833–6.980 |
| BJ-pruned | bf16 | 4.681 | 11.615 | 4.665–4.709 |
| BJ-pruned | fp32 | 4.958 | 6.044 | 4.948–4.989 |
| UJ-pruned | bf16 | 4.940 | 10.862 | 4.900–4.970 |
| UJ-pruned | fp32 | 4.941 | 5.981 | 4.898–4.954 |

Charged device time 437.4 seconds. All selected figures were generated from their single staged sweep and remain local.

[Full readout metrics](iteration_metrics.csv) · [Paired intervals](paired_bootstrap.csv) · [Archived-score drift](historical_drift.csv) · [Resource table](profile_summary.csv) · [Local figure index](figure_index.csv)

[Archived paper tables](paper_tables.md) · [Limitations](limitations.md) · [Next-stage priorities](next_stage_plan.md)
