# LC-009D CPU verification

| Interpreter | Passed | Skipped | Runtime |
| --- | ---: | ---: | ---: |
| WSL Python 3.10.16 | 7 | 0 | 5.39 s |
| WSL Python 3.11.11 | 7 | 0 | 5.75 s |
| Windows Python 3.13.2 | 7 | 0 | 4.28 s |

Synthetic checks cover candidate ID taxonomy, ambiguous multi-GT competition, stable input ties, ownership and cutoff, censored score absence, cross-stage GT reassignment, the fixed oracle mask, unchanged empty input, reproducible bootstrap, corrupt input and strict/inclusive gates. Clean native WSL source `0ac79a76d30c2c9d33df8a05071ede4c45691874`. [Input audit](input_audit.json)
