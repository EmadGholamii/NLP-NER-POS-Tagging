# Model artifacts

The original trained spaCy pipeline was referenced in the student report but not included with the submitted files. The original POS checkpoints and GloVe vectors were also absent. The maintained training commands create new artifacts in `results/runs/`, including selected weights and vocabulary metadata. The repository does not publish checkpoints trained on personal resumes.

The bundled POS demo checkpoint directory, if present, contains only models trained on the included synthetic POS examples. It demonstrates local loading and inference, not benchmark-quality performance.
