# LC-017A development results

**COMPLETE**. Both E40 EMA endpoints at 7,200 updates.

| Arm | E40 K4 MAE | RMSE | Local nAP | Actual training block calls |
|---|---:|---:|---:|---:|
| F | 16.87500 | 21.88550 | 0.347932 | 28800 |
| V | 17.50000 | 23.42648 | 0.345363 | 24294 |

F and V have matched updates and exposure with different training compute. The official batch is separate.

[E36–40 and checkpoint hashes](training/evidence.json) · [V K2](training/V2_development.json) · [V K3](training/V3_development.json) · [Training freeze](freeze.json)
