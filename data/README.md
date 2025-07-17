# Data

The original course data and the original model weights were not included with the supplied notebooks. No real resume texts, emails, or personal identifiers are distributed here. The original source references are documented below, not downloaded or included.

## Resume NER

Course dataset: [DataTurks – Resume Entities for NER](https://www.kaggle.com/datasets/dataturks/resume-entities-for-ner).

Obtain an authorized copy and put the course-provided train and test splits in `data/ner/train.jsonl` and `data/ner/test.jsonl` (or use `.json`). Optional `val.jsonl` is supported. Input is a JSON array or JSON Lines of DataTurks records with `content`, `annotation`, `label`, and `points` containing inclusive `start`, `end`, and `text`. If only the original single annotated file is available, pass it using `--source` to reproduce the approximate 80/10/10 split protocol (not necessarily the historical split).

Keep all real data private. Offsets and deduplication are checked. Prepared DocBin files and model directories may contain or memorize personal data and should not be committed.

## English POS

Course dataset: [batterydata/pos_tagging](https://huggingface.co/datasets/batterydata/pos_tagging).

Place the course-provided files in `data/pos/train.json` and `data/pos/test.json`. Both JSON Lines and JSON arrays are supported, with matching `words` and `labels` lists. Optional `val.jsonl` or `validation.jsonl` is supported. Labels should be POS tag strings; integer IDs are accepted and kept as string IDs, so decode them using the dataset's own label mapping first for interpretable reports.

For the original-style GloVe embeddings, obtain the authorized Stanford GloVe 6B 100-dimensional text file ([project page](https://nlp.stanford.edu/projects/glove/)) and place it in `data/embeddings/glove.6B.100d.txt`. Nothing is downloaded by the scripts. Without this file, vectors initialize randomly and remain trainable, which is not an exact reproduction of the original experiment.

## Demo

`demo/ner/` and `demo/pos/` are small, newly authored synthetic datasets, supplied for checking the pipeline offline. NER uses invented placeholder names and institutions and reserved `.invalid` addresses. These artificial examples are deliberately repetitive and not representative of actual resumes or POS corpora. Do not compare their metrics with the historical results.
