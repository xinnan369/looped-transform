# LC-009E execution authorization

The project owner directed “进入单组GPU正式训练” in Codex. The single-attempt scope was recorded on 2026-12-01T19:17:34.3557773+08:00 Asia/Shanghai. The technical COMMENT accepts CPU freeze commit `203d095309d4a8410617c84568f3855598557251` on tree `30762a2741d0094167c99c3936748442166fe80f`. The owner instruction provides the separate execution authorization. [Technical review](https://github.com/xinnan369/looped-transform/pull/66#pullrequestreview-6128127916) · [Issue #65](https://github.com/xinnan369/looped-transform/issues/65)

The scope covers one seed-42 RTX 3090 BF16 HQR-QP-LCU fit, 40 epochs and 7,200 updates, at most 1,800 charged seconds, zero retries, new downloads and disposable steps. The launcher checks exact source and local cache bindings.

| Binding | SHA-256 |
| --- | --- |
| Freeze | `791d6025bc4551851ef92f2d756baa7ccc7e9f08c0ee935f709ace0c8803f0cd` |
| Launch plan | `2b3a3e489c868ebc5c471b6234ff1e347e9c6a8ed5cd8ad1c911ae237192f411` |
| Recipe bytes | `cda3440eb94eb2997055295bacd23cc9648cc9738e7ef11401c59f56257670cd` |
| Normalized recipe | `fd9e17af5cb625dcd31c65a8d4ab6ee3c517e7d2605b78a6aad777bcdbccedec` |
| Manifest | `de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482` |
| Initial weight | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| Initial state | `081beff655543a9eb96ad9a55139262d7bf7dc35ff58e22a85d59eafca7eeb6e` |

[Execution evidence](training_results/evidence.json)
