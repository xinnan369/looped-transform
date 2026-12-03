# LC-022A · SHA dataset audit

**BLOCKED at T0.** The proposed 300-image training split and the 182-image official test split share one byte-identical JPEG. Issue #99 requires disjoint image content and a stop on mismatch.

| Manifest ID | Historical split | Requested split | JPEG bytes | Original heads | Cleaned heads |
|---|---|---|---:|---:|---:|
| train/IMG_121 | Internal validation | Training | 69,796 | 156 | 156 |
| test/IMG_98 | Official test | Official test | 69,796 | 153 | 153 |

Both JPEG files have SHA-256 `ce975ec8c254e18687c2a4485a6bd19e3b18e797cc94ce03883732a3ae5fe4ca`. The complete file bytes also compare equal. The two MAT files have different hashes and label counts. The historical 270/30 split put the training-side copy in internal validation. Moving all 30 internal validation images into training introduces overlap with the official test content.

| Original split | Images | Original GT | Cleaned GT | Audited OOB |
|---|---:|---:|---:|---:|
| Official train | 300 | 162,707 | 162,413 | 294 |
| Official test | 182 | 78,970 | 78,862 | 108 |

The CPU audit verified source directory membership, the historical manifest and development image/annotation commitments, coordinate base 0, and the original out-of-bounds rejection log. LC-001 inspected test labels for capacity auditing. The reviewed LC-002 pilot and LC-014A records describe model evaluation on development data. The proposed full-train overlap prevents an independent confirmation claim under the current protocol.

The run stopped before derived manifest or recipe freeze. Training and official SHA inference have zero executed updates and forwards. The audit contains IDs, hashes and counts only.

[Machine-readable evidence](data_audit.json) · [LC-014A exposure audit](../LC-014A/protocol.md) · [Issue #99](https://github.com/xinnan369/looped-transform/issues/99)
