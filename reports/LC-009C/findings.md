# LC-009C input finding

| Source for PRS E40 index | SHA-256 value |
| --- | --- |
| Issue #61, 57 characters | `5c5bdf4e07c4da31d9681f20298ae140e339db0c1c739edfa90081fc0` |
| Published index, retained WSL index and PR #60 archive seal, 64 characters | `5c5bdf4e07c4da31d9681f20298ae140e339db0c1c739edfa84457ba90081fc0` |

The issue value omits the seven-character sequence `84457ba`. Input metadata verification read the two copies of each required index and the original HQR and PRS seals. All three indices were present. The audit made zero GPU operations, device probes, model forwards, replays, optimizer updates and downloads. [Audit](input_audit.json) · [PRS seal](../LC-009B/training_results/e40_seal.json)

Criteria A through D remain unevaluated. The offline comparison awaits the corrected frozen input binding. [Protocol](protocol.md) · [Decision](decision.json)
