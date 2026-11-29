# LC-008B1 handoff

Submit the CPU freeze for independent acceptance. The proposed training job is one fresh S4-shift-768-LN-LCSR run with exactly 7,200 successful updates. The code and recipe can be reviewed now. A future authorization must bind the reviewed revision, source tree, config and initialization digests, manifest, local weight cache, time limits and exact scope. The local CPU audit entry accepts only the fixed recipe and never starts training.

Before a future run, prepare and test a dedicated authorization-bound launcher in LF format. Check it with `bash -n`, verify early and failed exits propagate correctly, bind any one-attempt record to the reviewed commit, and check GPU headroom and current work. Preserve the old replay wrapper and logs as historical evidence. An earlier allowance does not cover this candidate.

Keep formal Shared-2, report the historical negative outcomes, and wait for acceptance before proposing broader replication. [Frozen gates](protocol.md) · [Resources](resource_plan.md)
