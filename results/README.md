# Results and provenance

- `historical_metrics.json` contains the exact rounded original outputs for NER preprocessing and validation, NER entity/BIO evaluation, the POS baseline and the unidirectional GRU. The original per-entity test scores have a known document-presence counting flaw; the corresponding CSV is explicitly historical.
- `historical_ner_entity_metrics.csv`, `historical_ner_token_metrics.csv`, and `historical_pos_gru_tag_metrics.csv` are transcribed from the saved source notebook outputs. They have not been independently rerun. Original BiGRU numeric results are not established by the provided code.
- `ner_demo_preprocessing.json` records the new synthetic NER split and cleaning counts; it contains no newly measured NER model metrics because spaCy training was not run in this environment.
- `pos_demo_metrics.json` and `pos_demo_metrics.csv` record the real, freshly executed synthetic POS comparison, not results from course data. The JSON includes every model's validation and test reports, training history and frequent errors.
- `figures/` visualizes original validation history and the separate synthetic comparison.
- `validation.md` records the executed checks and limitations.
