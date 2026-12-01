# LC-009C input audit verification

| Interpreter | Passed | Skipped | Runtime |
| --- | ---: | ---: | ---: |
| WSL Python 3.10.16 | 3 | 0 | 0.31 s |
| WSL Python 3.11.11 | 3 | 0 | 0.31 s |
| Windows Python 3.13.2 | 3 | 0 | 0.21 s |

Synthetic tests cover exact digest and seal agreement, rejection of malformed digests even when observed files agree, and missing or corrupted native index files. The WSL audit finished in 0.033 seconds and exited with status 2 for the recorded PRS block. It loaded zero candidate arrays. [Audit](input_audit.json)
