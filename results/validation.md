# Validation record

Environment: Python 3.12.4, PyTorch 2.5.1 CPU, NumPy 1.26.0, scikit-learn 1.4.2.

- Automated tests: **15 passed, 1 skipped**. The skipped test requires spaCy.
- All three maintained notebooks executed in their default/demo modes: POS baseline (3 code cells), POS GRU/BiGRU (4), resume NER (4). The NER notebook performs preprocessing and exact scorer checks; its optional training cell was not enabled.
- All source modules compiled successfully.
- Both recurrent POS architectures completed six training epochs on the 100 synthetic train sentences, selected checkpoints on the 20 validation sentences, and evaluated all 24 test sentences (153 tokens) with matching token counts. The frequency baseline used the same splits.
- Bundled demo checkpoint loading and predictions were exercised for both architectures and the baseline.
- Prepared synthetic NER split contains 36 train, 12 validation and 12 test records; all six intended labels are present.

Limitations: spaCy was not installed in the available environment; an attempted dependency installation did not complete. The actual NER training and the spaCy-specific test were therefore not executed. The original course datasets, original checkpoints, and GloVe embeddings were unavailable. Requirements installation in an isolated fresh environment and full real-data training were not tested. Archived original notebooks were intentionally not executed.
