"""Independent, replayable inverse-CDF Beta(2,1) batch depth schedule."""

import numpy as np


SAMPLER_SEED = 20261203
UPDATES = 7200


def schedules():
    rng = np.random.Generator(np.random.PCG64(SAMPLER_SEED))
    # sqrt(U) is the inverse CDF for Beta(2,1); NumPy rint rounds ties to even.
    depths = np.rint(2 + 2 * np.sqrt(rng.random(UPDATES))).astype(np.uint8).tolist()
    return {"F": [4] * UPDATES, "V": depths}
