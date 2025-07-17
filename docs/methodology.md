# Methodology and revision notes

## Resume NER

The six labels are College Name, Location, Designation, Email Address, Name and Skills. The supplied notebook trained an English blank spaCy NER pipeline over 20 epochs on 176/22/22 resumes, and selected a model using validation micro entity F1 (best recorded epoch 18, F1 0.5678). The original report described validation as macro, but the code counts all entities jointly.

The original preprocessing searched nearby text when offsets disagreed, then removed overlapping spans. The maintained version converts inclusive offsets to exact half-open offsets, trims whitespace, rejects ambiguous nearby matches, keeps negative documents, deduplicates and preserves provided held-out membership when available. It rejects unresolved annotations, records the counts, and drops whole documents containing remaining tokenizer-unaligned spans rather than silently contracting gold spans. This may change the retained population; check generated preprocessing statistics before interpreting metrics. The historical random split is not guaranteed to match a new split.

Entity scoring uses exact (start, end, label) equality within each document. The original test scorer used `any` per label per document for TP, FP and FN, undercounting multiple instances. Its per-label entity scores are retained only as historical flawed outputs. The maintained code reports actual counts, per-class precision/recall/F1, micro and macro summaries (including all six labels), and BIO as well as coarse entity-type token reports. Token accuracy alone can be misleading because most tokens are outside entities.

## POS tagging

The frequency baseline uses original case-sensitive surface forms and a most-common training tag for unfamiliar tokens. Both recurrent models lower-case words, add an initial-capital feature, use trainable embeddings (optionally initialized from GloVe 100d), a multi-layer GRU, dropout, a linear classifier, weighted cross-entropy and Adam. GRU and BiGRU use the same split and configuration other than directionality.

The supplied neural notebook ran a unidirectional GRU. It produced a test-length mismatch error in one cell and later printed a successful evaluation (accuracy 0.9443). The report describes BiGRU but the supplied notebook does not independently execute it. The revised pipeline trains both models separately, packs variable-length sequences so backward recurrence does not depend on batch padding, masks padding in the loss, never predicts a padding tag, retains unseen gold test labels for evaluation even when excluded from loss, generates all token predictions from the matching sentence, and chooses the checkpoint by validation macro F1. Test metrics are calculated only after each candidate is selected by validation.

The test report includes macro precision/recall/F1, accuracy, per-class scores, most frequent gold/prediction confusions, and lowercase OOV accuracy. The latter is a diagnostic shared definition; the frequency baseline itself is case-sensitive. The included historical accuracy used the original split and is not directly comparable to the deduplicated corrected protocol.

## Reproducibility limits

No course dataset, GloVe vectors or original learned checkpoint was supplied. The project includes only separately authored synthetic demonstrations, original notebook sources (outputs stripped), and exact rounded historical statistics extracted from saved outputs. Reported BiGRU superiority is not independently verified. Do not interpret demo results as real-world accuracy. Use the original authorized data and local embeddings to rerun the maintained experiments.
