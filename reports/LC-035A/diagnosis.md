# LC-035A · MDC-64 scope and diagnosis

CCTrans Figure 1 and the regression head description specify three convolutional columns with subsequent dilation, BN and ReLU, concatenation, a shortcut and final 1×1 regression. MDC-64 uses our fixed 64-channel widths and 3×3 second kernels, alongside the original stride-four BD-R fusion. [CCTrans v1](https://arxiv.org/pdf/2109.14483v1).

BD-R recovered counting overall while averaging 35.4566 predicted people on zero-GT public development images. BD-RB reduced this to 28.3455 and missed the practical jointly registered criteria. This experiment uses the BD-R prior and loss. Improved spatial density from the new head is a prospective hypothesis. The run has no equal-parameter single-scale control.

The adaptation adds 578,688 parameters (35.34%) and 18,924,699,648 nominal final-512 FLOPs (46.88%). The latter excludes BN, ReLU, shortcut addition and traffic. See [operator accounting](architecture.json).
