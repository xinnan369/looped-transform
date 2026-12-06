# LC-038A · Cohort gate stopped

[Issue #131](https://github.com/xinnan369/looped-transform/issues/131) requires seeds 43 and 44 to replicate the archived BJ/UJ seed-42 training recipes on SHA and SHB. The reviewed stacking base is PR #130 at ef1f66767d648ce8a893f826cb3efc9489c1e102, owner review 6210779366. This CPU audit compares the requested training and test sets with the original frozen manifests and their checkpoint seals.

The issue specifies SHA300 with a final physical batch of 4 and also requires the exact archival cohort. These requirements conflict. The authorized LC-022A exclusion removed train/IMG_121 because its JPEG bytes match test/IMG_98. The official test keeps all 182 images. The archived seed-42 SHA BJ/UJ both used the SHA299 derived manifest with a final batch of 3. See the [original data audit](../LC-022A/data_audit.json), [owner-approved exclusion](../LC-022A/protocol.md) and [LC-037A checkpoint bindings](../LC-037A/freeze.json).

The SHA299 alternative would preserve 38 updates per epoch and 3,040 per SHA arm. SHB400 would preserve 50 per epoch and 4,000 per SHB arm. Together, the eight proposed runs would still total 28,160 updates and would expose 223,680 image crops. The approved task currently lists 224,000 exposures. The per-arm schedules cannot be frozen for execution until the owner confirms which cohort specification governs.
