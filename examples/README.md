# Public research example

IDRiD_006.jpg is the original IDRiD Disease Grading test image 006. Its reference grade is severe (3). Porwal et al., Indian Diabetic Retinopathy Image Dataset, IEEE DataPort (2018). [Source](https://doi.org/10.5281/zenodo.17219542) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The comparison resizes display images and adds explanatory overlays.

The public example at /research/example accepts no uploads or patient identifiers. It generates one screening grade and a report in the standard format without creating a patient record.

The deployed 448 px classifier uses a mirrored view, a balanced advanced detector, and conditional grade classifiers fitted on 321 IDRiD training images after duplicate exclusions. On the official 103-image test, it matched 66 grades and missed four advanced cases. This is exploratory within-source evidence and does not support autonomous screening.

The private bundle is read from the configured reports bucket under research/<bundle SHA-256>.npz. Its digest and source checkpoint are pinned in research_model.py. Never commit the bundle or any patient images. Production requires the verified bundle. The demo assumes a single worker with threads.
