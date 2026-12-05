# LC-033A · Archived failure and CPU diagnosis

LC-032A reports show early near-zero BD count mass despite positive targets. Initial overcount and weak recovery gradients at tiny mass are hypotheses. The two proposed changes are evaluated jointly.

| Arm | Epoch | Target mean mass | Predicted mean mass |
| --- | ---: | ---: | ---: |
| BD | 10 | 59.638 | 0.789 |
| BD | 20 | 57.746 | 0.346 |
| BD | 40 | 58.041 | 0.320 |
| BD | 60 | 57.230 | 9.345 |
| BD | 80 | 57.123 | 17.318 |
| UD | 10 | 59.638 | 0.665 |
| UD | 20 | 57.746 | 0.350 |
| UD | 40 | 58.041 | 0.319 |
| UD | 60 | 57.230 | 2.159 |
| UD | 80 | 57.123 | 5.266 |
| BJ | 10 | 59.638 | 0.570 |
| BJ | 20 | 57.746 | 0.380 |
| BJ | 40 | 58.041 | 26.437 |
| BJ | 60 | 57.230 | 43.339 |
| BJ | 80 | 57.123 | 45.925 |
| UJ | 10 | 59.638 | 0.637 |
| UJ | 20 | 57.746 | 17.613 |
| UJ | 40 | 58.041 | 30.146 |
| UJ | 60 | 57.230 | 46.666 |
| UJ | 80 | 57.123 | 47.041 |

Historical BD development validation MAE 249.5111, RMSE 865.3100, bias -233.3654. Its 5 highest-density images contribute 81.60% of SSE.

E1 train-only prior uses 182,245 heads over 113,909,592 valid cells (821 empty and 90 padded crops). FP32 initial full-crop count changes from 370.496 to 58.979.
See the [synthetic factorial](synthetic_factorial.csv) and [gradient probes](synthetic_gradient.csv). The FP32 and BF16 probes use no optimizer updates or real-image forwards. Numerically underflowed softplus provides no assured recovery gradient.
