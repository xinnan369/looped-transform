# LC-038A · Registered three-seed replication

[Issue #131 correction](https://github.com/xinnan369/looped-transform/issues/131#issuecomment-7458579893) authorizes the exact archived SHA299 cohort. SHA retains all 182 official test images and excludes train/IMG_121, the duplicate of test/IMG_98. SHB uses 400 training images and 316 test images. The original blocked audit is preserved at 5ff3c4edc806dae9542285d2b2a8ecb44ac61e55.

The worker executes SHA then SHB. Within each dataset it runs seeds 43 then 44, with BJ then UJ at each seed. The eight independent runs end at E80 and use 28,160 updates and 223,680 crops. The worker seals all eight endpoints before the 1,992 official model-image evaluations. The single GPU attempt has a shared 14,400-second cap and requires 12 GiB free.

The freeze records configurations, cohort and source fingerprints, optimizer identities, initial fingerprints, seed streams, paired exposure trajectories, and the fixed evaluation and reporting protocol. Seed 42 uses only the original official per-image archive.
