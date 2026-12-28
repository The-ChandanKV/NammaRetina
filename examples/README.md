# Public research example

IDRiD_006.jpg is the original IDRiD Disease Grading test image 006. Its reference grade is severe (3). Porwal et al., Indian Diabetic Retinopathy Image Dataset, IEEE DataPort (2018). [Source](https://doi.org/10.5281/zenodo.17219542) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The comparison resizes display images and adds explanatory overlays.

The public example at /research/example takes no uploaded images or patient identifiers. Authenticated users can also select Compare both models from an accessible report. This creates a temporary research comparison without changing the saved grade or visit history.

The original 224 px classifier remains primary. The 448 px comparator uses a mirrored view, a balanced advanced detector, and conditional grade classifiers fitted on 321 IDRiD training images after duplicate exclusions. On the official 103-image test, it matched 66 grades and missed four advanced cases. This is exploratory within-source evidence. Neither classifier is suitable for autonomous screening.

The private comparison bundle is read on demand from the configured reports bucket under research/<bundle SHA-256>.npz. Its digest and source checkpoint are pinned in research_model.py. Never commit the bundle or any patient images. The original application can run independently of this artifact. The comparison queue assumes a single worker with threads.
