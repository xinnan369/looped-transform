# LC-007L loop-specific normalization result

`COMPLETE / READY_FOR_REVIEW`. The one seed-42 run completed 40 epochs and 7,200 optimizer and EMA updates. CPU archival verified the checkpoint, initialized state, and actual crop, image order, LR and exposure against both 768 controls for all 40 epochs. The [epoch index](epoch_index.csv) covers 14,120 indexed records. The [normalization diagnostics](loop_norm_diagnostics.csv) contain 640 unique epoch/policy/loop/norm rows.

## Primary endpoint

E36–40 final EMA uses equal epoch weights. The historical models used the same validation split and 512 evaluation tiles, with non-contemporaneous execution.

| Seed-42 model | MAE | Local nAP | RMSE | TP | FP | FN | Signed count error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S768 | 19.700 | .346196325 | 25.968 | 3,066.8 | 1,760.6 | 1,228.2 | +532.4 |
| U768 | 19.160 | .351293879 | 25.974 | 3,070.2 | 1,730.0 | 1,224.8 | +505.2 |
| S768-LN | 18.915 | .345699052 | 24.675 | 3,082.2 | 1,759.4 | 1,212.8 | +546.6 |

MAE fell by .785 versus S768 and .245 versus U768. The MAE gain cleared the S768 practical margin and fell short of the U768 practical margin of 18.5852. Local nAP fell by .000497273 and .005594826, respectively, so both two-metric directions failed. The RMSE, FP and FN guards passed against both references. MAE CV was 4.86%, below its 10% ceiling. Final loss changed −4.02% from E31–35 to E36–40, beyond its absolute 3% limit. Both joint comparisons failed and the earlier historical crop failures are preserved. Shared-2 aux+EMA remains the formal baseline. [Decision and guards](research_decision.json)

Final E40 EMA was 19.375 MAE and .345003032 nAP. Final live E36–40 was 21.780 and .345086475, and live E40 was 25.000 and .344883908. [Endpoints](endpoints.csv) · [Grouped density/stage and state/update RMS](metrics.csv) · [Per-image signed error and cancellation](images.csv) · [Paired stage changes](stagewise_correction.csv)

## Observed affine specialization

At E40 the six later EMA norms differ from the corresponding first-loop norms by .1402–.3227 in gamma L2 and .0642–.1218 in beta L2. E40 per-batch mean live gradient L2 across the eight norm pairs ranges from .00182 to .00936 for gamma and .00161 to .01530 for beta. These describe distinct learned parameters and training signals. One seed and historical controls do not establish that affine divergence caused changes in MAE or nAP. [All gradient and affine statistics](loop_norm_diagnostics.csv)

[Resource audit](resource_audit.md) · [Execution and artifact digests](run_evidence.json) · [Runtime exposure and initialization check](preflight_cpu.json)
