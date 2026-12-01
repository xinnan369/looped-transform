# LC-009F CPU verification

| Interpreter | Passed | Skipped | Runtime |
| --- | ---: | ---: | ---: |
| WSL Python 3.10.16 | 99 | 0 | 15.40 s |
| WSL Python 3.11.11 | 99 | 0 | 13.53 s |
| Windows Python 3.13.2 | 91 | 8 | 39.91 s |

Windows skipped eight GNU timeout and shell wrapper cases exercised in WSL. The targeted matrix includes HQR and QP-LCU regression tests, exact stage-3 and diagnostic parity, unchanged outputs and gradients at QPR coefficient zero, RNG/state/BN parity, native FP32/BF16 floors, teacher cache restoration after success and fault, strict cutoff and distance equality, ambiguous and outside-crop heads, empty and padded crops, resume checks, exact launch scope and archive STOP. The synthetic and metadata phase took no optimizer steps. Tested source `836914367f8a5736e27ed7397a3220c99c13b8a1`. [Audit](initialization_audit.json)
