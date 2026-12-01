# LC-009G runtime safeguards and resources

Preflight benchmarks were skipped by owner instruction. Before each arm the runtime required the historical batch-2 peak-reservation proxy scaled by four plus 4 GiB physical free memory. It maintained at least 4 GiB actual free memory in the guarded fit. The former wall-time cap was waived for the 160-epoch run.

The existing dense final-only 512-pixel inference estimates are 55.690 GFLOPs for QPR and 41.144 for Unshared. QPR adds a detached training read to the HQR model. Actual time, process peak reservation and parameter counts are in the runtime evidence. [Training results](training_results.md) · [Initialization](initialization_audit.json)
