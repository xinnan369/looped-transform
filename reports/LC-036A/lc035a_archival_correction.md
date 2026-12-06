# Archival correction · LC-035A trainable parameters

The reviewed LC-035A freeze at dc6f8c7 records 1,637,505 in plans.BD-RC64.trainable_parameters. The correct number is 2,216,193. The original entry retained the BD-R count when building the MDC plan. The reviewed LC-035A architecture accounting and sealed training manifest both record 2,216,193 total parameters. Reconstructing its original configuration and summing parameters with requires_grad independently yields 2,216,193.

Original freeze SHA-256: 55f25314cd67f07d6b2d090bf71c6cdada4550c222c6ac28c15a09589ab0d01a. This note records the correction alongside the LC-036A run. The historical freeze remains the original execution record. LC-036A explicitly records the computed trainable count and audits optimizer coverage.
