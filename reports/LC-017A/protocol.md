# LC-017A · Continuous-time depth screen

F and V share the shifted HQR + QP-LCU architecture and start from the same tensors. F executes four calls per update. V uses a frozen independent PCG64 schedule that transforms uniform draws through the Beta(2,1) inverse CDF and rounds to K = 2–4. Both arms optimize the same sampled crops and targets for 7,200 updates each.

For each call, the shared gate MLP receives the start and end times as an interval with eight Fourier frequencies per endpoint. Its last affine starts at zero. The FP32 scales apply to the attention residual, FFN residual and state. The four original LoopNorm affine pairs are anchors at quarter-time endpoints. The block uses the exact anchor at matching times and functional layer normalization with linearly interpolated affines between anchors. The original alternating shift follows call index.

Both arms supervise the midpoint after floor(K/2) calls with weight 0.25 and supervise the final readout. HQR uses the actual midpoint geometry. QP-LCU uses only the actual final readout. The log reports per-depth gate/state statistics and active LoopNorm gradients. E40 EMA uses the live BN buffers. Development uses 360/40 SHB images with 768 native training crops. The matched K4 evaluation is the primary direct comparison.

The separate official batch is eligible after complete training archive verification. It scores F4, V4, V2 and V3 once each on identical SHB official images. A and U reuse the archived ledgers. The two-depth and three-depth runs recalibrate their full time intervals. The training compute differs by design. The screen uses one seed and a previously exposed SHB test set. SHA remains sealed.

[Issue #88](https://github.com/xinnan369/looped-transform/issues/88) · [Déjà View §3.4](https://arxiv.org/html/2605.30215v1#S3.SS4)
