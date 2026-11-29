# LC-007L resource audit

The single attempt ran on one RTX 3090 from 07:03:28 to 07:17:38 Asia/Shanghai on 2026-11-29 and exited with status 0. Run commit `1c594bd356909022fee9d0bf6fc8ee4235e1f2c8`, source tree `f2150bca5509a7351435d04df4902004bcf5a592`, config SHA-256 `4ab8b7622ebc50f9341ef4087d3821d62d0ec2e59e82a8d9e21fa6090d551f3c`. The authorization binds the current owner-directed launch and records the absence of independent review at launch. [Authorization](authorization.json) · [Run evidence](run_evidence.json)

| Measure | Observed |
| --- | ---: |
| Launcher wall time | 14 min 10 s |
| Charged time / ceiling | 830.814 / 1,800 s |
| Runs / epochs / successful updates | 1 / 40 / 7,200 |
| Peak process allocated | 1,463,100,928 bytes (1,395.32 MiB) |
| Peak process reserved | 1,738,539,008 bytes (1,658 MiB) |
| `nvidia-smi` free at preparation snapshot | 22,868 MiB |
| CUDA runtime free at preflight / cleanup | 24,436,015,104 / 22,596,812,800 bytes |
| Local disk free at preparation snapshot | 97,209,430,016 bytes |
| External downloads / disposable updates | 0 / 0 |

The GPU memory interfaces were measured at separate times. The preparation snapshot listed zero compute processes. The 164 measured phases contain zero failures. The process used no artificial memory quota and the GPU attempt experienced no OOM, timeout or retry. The raw checkpoint and runner log stay local with path, byte size and SHA-256 in the evidence.
