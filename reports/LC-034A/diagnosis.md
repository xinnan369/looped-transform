# LC-034A · Empty-crop diagnostic

LC-033A recovered the training mass ratio but predicted a mean 35.4566 people on the 35 zero-GT development images. The total was 1240.9823, empty-image RMSE was 114.1859 and ID 3348 predicted 636.9691. Archived BD and BJ empty means were 1.7326 and 3.9634. This previously observed cohort sets the declared comparison.

For an empty crop with predicted mass P, the new residual is 2P/(sqrt(1+P)+1). Its count-only SmoothL1 derivative is min(residual,1)/sqrt(1+P). At large mass it falls between the original BD and BD-R gradients. At P=0 it is zero. The detached prior and unchanged spatial term do not establish which intervention caused the observed training behavior.

The archived positive-only BD-R MAE is 120.619864712. The allowed 5% increase sets a ceiling of 126.650857947.

ID 3348 is reported descriptively. No image-specific tuning, hidden-test evaluation, CPU optimizer update or real-image forward was used.

[Synthetic count-gradient checks](synthetic_gradient.csv)
