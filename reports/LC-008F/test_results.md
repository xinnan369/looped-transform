# LC-008F CPU verification

| Environment | Passed | Skipped | Pytest elapsed |
| --- | ---: | ---: | ---: |
| WSL conda Python 3.10.16 | 109 | 0 | 20.67 s |
| WSL existing venv Python 3.11.11 | 109 | 0 | 20.98 s |
| Windows Python 3.13.2 | 104 | 5 | 43.92 s |

The focused suite covered original targets and confidence refinement and the LC-008A through LC-008F tests. WSL used a clean local bundle at `584003a2667f52794e250f2c0736509c8ced46e2`; Windows used the same tracked code. CUDA visibility was disabled. Five Windows skips require POSIX shell behavior. WSL exercised LF, `bash -n`, dummy exit 23 and a shortened timeout exiting 124. No synthetic optimizer updates occurred.

LCPR tests cover fixture-level FP32/BF16 p and native-stage parity, FP32 zero-residual identity, controlled signed recursion and gradients, extreme finite values and rejection of nonfinite states. They verify default-off configuration and resume guards, final readout equality and independence across calls, per-path module read counts, deterministic IDs and native coordinates, empty and padded tile populations, counterfactual unavailability, same-forward seal, capture scheduling and partial-archive stop. The metadata-only audit validated 40 historical S768/U768/LN trajectory rows, cached asset hashes, 240 historical candidate files and initialized tensors and optimizer/EMA coverage. The final GPU run and end-to-end archive remain unmeasured in this phase. [Audit](initialization_audit.json)
