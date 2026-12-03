# LC-021A · Train-only SHB execution

**COMPLETE**. All five train400 runs completed at E40 EMA step 8000 with zero validation sweeps.

Training used 2430.1 seconds of the shared 10,800 second GPU cap.

| Arm | Updates | Checkpoint SHA-256 | Peak reserved bytes |
|---|---:|---|---:|
| A | 8000 | 78c18d117376a381a053c68081caa9f3678e04461b642482a53c7edca30918d4 | 1,891,631,104 |
| B | 8000 | b970451d8f39eb1ed1bfa1db3cf86413749cf504d7471fc57b1064f33399bb2f | 1,866,465,280 |
| C | 8000 | 5e033861bd3b7559fd1542d20e2b42c358a8b7c4175762aadb15b0e756e64842 | 1,891,631,104 |
| D | 8000 | a7ff92c247c4cace054973b18a0a2a9b2d0e332aaa64bc2fed7638e0a11f0d4a | 1,732,247,552 |
| U | 8000 | 0a808d11b8ce974251244d7aad7bb020ebac8e9836cf418d070593c0737ecf8c | 1,782,579,200 |

[Training hashes and logs](training/evidence.json) · [Per-update records](training/updates.csv) · [Frozen data and schedules](freeze.json)
