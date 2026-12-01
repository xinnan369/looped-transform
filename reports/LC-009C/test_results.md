# LC-009C CPU verification

| Interpreter | Passed | Skipped | Runtime |
| --- | ---: | ---: | ---: |
| WSL Python 3.10.16 | 9 | 0 | 4.88 s |
| WSL Python 3.11.11 | 9 | 0 | 5.16 s |
| Windows Python 3.13.2 | 9 | 0 | 4.66 s |

Synthetic tests cover exact and malformed input bindings, missing and corrupt files, whole-image routing, identical-arm parity, stable tied scores, pooled AP, count-window aggregation, reproducible paired draws and gate boundaries. The diagnostic ran from a clean WSL checkout at source `53dca4dcff117177af2d3cc91585267b21f0e097`. [Input audit](input_audit.json)
