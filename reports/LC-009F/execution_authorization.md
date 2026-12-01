# LC-009F execution authorization

The project owner directed “执行单组 QPR 正式训练” in Codex. The single-attempt scope was recorded on 2026-12-01T21:45:22.6082233+08:00 Asia/Shanghai. The technical COMMENT accepts CPU freeze commit `85d1da0540804880446b7361a34720752892ada7` on tree `f70592af1a4d4ee30d5d560d4f987a138aadfead`. The owner instruction provides the separate execution authorization. [Technical review](https://github.com/xinnan369/looped-transform/pull/68#pullrequestreview-6132452273) · [Issue #65](https://github.com/xinnan369/looped-transform/issues/67)

The scope covers one seed-42 RTX 3090 BF16 HQR-QP-LCU-QPR fit, 40 epochs and 7,200 updates, at most 1,800 charged seconds, zero retries, new downloads and disposable steps. The launcher checks exact source and local cache bindings.

| Binding | SHA-256 |
| --- | --- |
| Freeze | `0b59dbf7eb2d6031a4af2596d9b436ec696884dbd89632b9480a265d7e2fead7` |
| Launch plan | `c98f934cde724d1b17f01062a5a2310d2038231da56c7430c0ad509b7a0f6abe` |
| Recipe bytes | `ef92a2ef592cf37b30e07b9b2ac71c004ae8b2c53e77687b260a2ae20c34abb4` |
| Normalized recipe | `ab40c4f64b0253f7c17c220af07b067f38a53a003e88f18cecf51ca566be65ac` |
| Manifest | `de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482` |
| Initial weight | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| Initial state | `081beff655543a9eb96ad9a55139262d7bf7dc35ff58e22a85d59eafca7eeb6e` |

[Execution evidence](training_results/evidence.json)
