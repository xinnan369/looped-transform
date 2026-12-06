# LC-038A · BLOCKED

The cohort preflight stopped before model construction. SHA300 would include the exact duplicate of an official test image. SHA299 would match seed 42 but differs from the explicit T2 cohort size and final-batch size in Issue #131. Both local JPEGs were rehashed and match the original collision audit. The four seed-42 checkpoint byte hashes, both frozen manifests, and the historical matched scores were verified read-only.

| Cohort | Issue train images | Archived train images | Issue final batch | Archived final batch | Official test images |
| --- | ---: | ---: | ---: | ---: | ---: |
| SHA | 300 | 299 | 4 | 3 | 182 |
| SHB | 400 | 400 | 8 | 8 | 316 |

The eight new arms have zero training updates and zero model-image forwards. The archive contains [seed-42 per-arm scores](seed_metrics.csv), [preflight output](tests.txt) and [hashed cohort evidence](freeze.json). No three-seed summary can be calculated until the approved matched runs exist.
