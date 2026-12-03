# LC-019A · Shared-3 plus independent final block

The registered architecture S3+U1 uses the F4 configuration with the single opt-in `independent_final_block`. Calls 1–3 reuse the same WindowBlock. Call 4 uses a separate exact clone of its attention and FFN tensors at initialization, with the original fourth LoopNorm anchor. The clone has no private LayerNorm parameters. TimeGates, four intervals, shift sequence, decoder, HQR midpoint/final and QP-LCU final objective retain the F4 recipe.

The control's archived initial state and crop, image, target and learning-rate trajectories gate training. One seed-42 hybrid receives 7,200 successful updates over 40 epochs with fixed K=4. Each update records learning rate, loss, total and W4 gradient norm, QP selection and HQR rank loss. The archived checkpoint retains FP32 EMA parameters, live BN buffers, strict config and optimizer provenance.

Once training completes and its checkpoint and trajectory verify, one additional native E40 pass covers the 40 development images and one official pass covers the 316 SHB images. The official cohort, asset and annotation hashes and both GT policies are frozen separately. F4/U4 use their existing native predictions. SHA official stays sealed.

The screening gate requires lower original MAE and RMSE and higher pooled Local nAP for all three metrics against each comparator. Bootstrap pairs image IDs over 2,000 draws with seed 2000, recomputing pooled AP per draw. The result archive includes a separate native-coordinate recomputation of group metrics and FP subtype counts. The single seed and previously exposed SHB benchmark limit interpretation to model screening.

[Issue #93](https://github.com/xinnan369/looped-transform/issues/93) · [Reviewed LC-018A base](https://github.com/xinnan369/looped-transform/pull/92)
