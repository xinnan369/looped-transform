# Frozen B-Aux (BJ)

B-Aux uses the original shared unshifted K4 architecture with truncated ImageNet1K-V1 ResNet18, width 192, six attention heads and window size 8. The same attention and feed-forward core executes four times with step-specific LoopNorm and continuous-time gates. The density projection and training-only point readouts attach to the fused stride-four maps. The frozen JSON contains the exact dataset-specific configurations, training totals and checkpoint hashes.

```mermaid
flowchart LR
    I[Native RGB tile] --> R[Truncated ResNet18 P2 and P3]
    R --> T[Projected tokens]
    T --> C1[Shared core iteration 1]
    C1 --> C2[Shared core iteration 2]
    C2 --> C3[Shared core iteration 3]
    C3 --> C4[Shared core iteration 4]
    C2 --> F[Stride-four fusion and readout]
    C4 --> F
    R --> F
    F --> D[Density projection and FP32 softplus]
    F -. Training .-> P[Point confidence and offsets with HQR refinement]
    P -. Training .-> S[Point loss, HQR, QP-LCU and QPC]
    D --> O[Fractional tile ownership and count]
```

For each crop and readout, the spatial term is the summed squared error over valid stride-four cells divided by max(1, N), with N the target count. The Gaussian target uses sigma 2 cells and truncation radius 6 cells. Each point contributes unit mass after clipping to the valid crop, including points beyond two-slot point capacity. The relative-count residual is (predicted valid mass minus N) divided by max(1, N), followed by SmoothL1 with beta 1 and weight .1. The density components are averaged over crops and use final plus .25 times midpoint. The recovered log-count experiments use a different objective and are excluded from B-Aux.

Point supervision uses binary sigmoid focal BCE with gamma 2 and positive/negative weights .25/.75 plus SmoothL1 coordinate regression on assigned positives, normalized by max(1, assigned positive slots). The final point loss additionally includes HQR ranking (weight .05), QP-LCU (.02) and QPC (.05). HQR compares selected background logits with quality-weighted positive logits using a softplus margin. QP-LCU applies a detached-anchor softplus penalty to eligible unassigned neighbors under strict full-scene distance checks. QPC weights positive confidence BCE by the detached fraction of localization tolerances satisfied. The midpoint base point loss has weight .25. See the fixed implementations in [training.py](../../src/loopcrowd/training.py), [targets.py](../../src/loopcrowd/targets.py), [HQR](../../src/loopcrowd/hqr.py), [QP-LCU](../../src/loopcrowd/qp_lcu.py) and [QPC](../../src/loopcrowd/qpc.py).

B-Aux training uses 1,639,451 parameters. The full-dual final-512 graph uses 54,948,315,136 nominal dense FLOPs. The strict density-only deploy retains 1,637,505 parameters and uses 40,364,195,840 FLOPs. SHA historically scored the full-dual graph. SHB and NWPU historically scored the pruned graph. Strict pruning removes six point/coordinate tensors and keeps the common parameters and live BN buffers. The paper tables retain original scores.
