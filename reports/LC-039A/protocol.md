# LC-039A · Native tile comparison

Issue [133](https://github.com/xinnan369/looped-transform/issues/133) uses the accepted LC-038A revision d01e513dc8b8095192139418129b75ddd82deeba and LC-037A registry. Each domain uses its own original seed 42 E80 B-Aux, restored EMA and live BN, with exactly the six point-only keys removed. Single density readout after four shared iterations, batch one, native RGB normalization, BF16, no rescaling. No training, adaptation, calibration, ensembling, hidden test or external submission.

Run SHA test (182), SHB test (316), NWPU public validation (500) at each size, in order 512, 768, 1024. SHA training excluded the duplicate and used 299 images. Match archived IDs and counts. Stop before larger sizes if any absolute 512 count deviation exceeds 0.0001. Expected baseline MAEs are 73.467512, 12.511605 and 107.884426 respectively. Use nominal overlap 128, end-aligned tiles, zero padding, stride-four fractional ownership and cleaned GAME points. Count error uses original GT. One serial RTX 3090 attempt, 12 GiB minimum free, 5,400 seconds including five synthetic warmups per dataset and size. Record 52,797 real forwards over 2,994 image evaluations plus 45 warmups. Synchronized image latency includes geometry, file decode, preprocessing, copies, inference, integration and GAME, excluding CSV output. Processed pixels count repeated overlap and padding.

Compare 768 primarily and 1024 exploratorily against 512. Delta equals larger minus baseline. Negative MAE differences favor the larger size. Report percent relative to baseline, strict absolute-error improvement fraction, signed bias, RMSE, positive-only NAE, GAME 0–3 and paired percentile intervals from 2,000 image resamples using NumPy default_rng(2000) and identical indices for both arms. These intervals describe fixed weights on observed development cohorts.

Keep full cohorts primary. Report historical SHA/SHB density strata, original-count bands 0, 1–100, 101–500, 501–5000 and >5000, three paired padding strata, NWPU empty predictions, extreme absolute error sums and contributions, plus sensitivity excluding the five extreme cases. Empty strata have blank estimates. Changes in padding, context and overlap limit causal interpretation. No truth-conditioned tile selection. Flag 768 for future confirmation only if at least two MAEs fall by 2% or more, remaining MAE increases by at most 1%, and every RMSE increases by at most 3%. Otherwise retain 512. Keep paper results fixed.

## Commands

Run in the existing WSL environment with PYTHONPATH=src:. and the cached dependencies. Use CPU for tests, freeze and archive.

```sh
python -m pytest -q tests
python -m pytest -q tests/test_lc039a.py
python -m scripts.eval_lc039a
python -m scripts.eval_lc039a --run "$run"
python -m scripts.archive_lc039a --run "$run"
```

The worker records eval.started_at, eval.log, eval.exit and eval.ended_at in its unique local run directory. Archive only scalar diagnostics and provenance.
