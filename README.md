# NLP: Named Entity Recognition and POS Tagging

Two academic NLP experiments: **resume entity extraction** with spaCy, and **English part-of-speech tagging** using a frequency baseline and multi-layer GRU/BiGRU taggers with trainable embeddings.

The maintained code separates data preparation, training, inference, and evaluation. Historical results are preserved separately from newly executed synthetic demonstrations.

## 1. Resume named entity recognition

The pipeline extracts six entity types: College Name, Location, Designation, Email Address, Name and Skills. It handles DataTurks-format annotations, offset validation and repair, overlapping entity spans, tokenizer alignment, reproducible splitting, and exact entity- and token-level evaluation.

Historical notebook: 220 processed resumes (176 train, 22 validation, 22 test), 20 training epochs, 0.5678 best validation micro entity F1 (epoch 18). Historical test token accuracy was **93.61%**, and BIO macro F1 was **69.27%**. The original per-entity test scorer counted document-level presence rather than each entity instance; those scores are retained for transparency, not presented as corrected metrics.

## 2. Part-of-speech tagging

Models:

- Most-frequent tag baseline with a train-only fallback.
- Two-layer unidirectional GRU with casing features, dropout, class weighting and trainable embeddings.
- Bidirectional GRU with packed variable-length sequences.

Historical results as printed by the supplied notebooks:

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Frequency baseline | 91.24% | — | — | — |
| GRU | 94.43% | 82.93% | 84.84% | 80.89% |
| BiGRU | Not verified | — | — | — |

The historical GRU notebook first raised a token-count mismatch and later printed the above metrics. The report describes BiGRU qualitatively, but the supplied notebook executed only the unidirectional GRU. No original model weights or datasets were supplied.

![Historical validation curves](results/figures/historical_validation.png)

### Executed synthetic demonstration

To validate the revised POS workflow without the original corpus, all three models were evaluated on the same small synthetic split (100 train, 20 validation, 24 test sentences). GRU and BiGRU were trained for six epochs on CPU using 24-dimensional randomly initialized trainable embeddings, 24 hidden units and two layers; the best checkpoint for each was selected by validation macro F1.

![Synthetic POS comparison](results/figures/pos_demo_comparison.png)

The synthetic data consists of repeated simple patterns, so the frequency baseline attains perfect scores here. **This is a software demonstration, not a real-world benchmark, and the numbers cannot be compared with the historical results.** Both recurrent checkpoints and the matching vocabulary are included in `models/pos_demo/`.

The NER preprocessing and exact scoring tests were exercised on synthetic examples. Actual spaCy training and the spaCy-specific alignment test were not run because spaCy was unavailable in the validation environment; installing the requirements and running the commands below enables the intended workflow. No corrected real-corpus NER score is claimed.

## Quick start

The project was checked with Python 3.12. Create an environment from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Train and compare POS models using only the included demo data:

```bash
python -m src.pos.train --data-dir data/demo/pos --output results/runs/pos_demo --epochs 6 --embedding-dim 24 --hidden 24 --batch-size 16 --learning-rate 0.01
python -m src.pos.predict --run-dir models/pos_demo --model bigru The analyst reads reports .
```

Train the spaCy NER pipeline on the synthetic demo after installing spaCy:

```bash
python -m src.ner.train --data-dir data/demo/ner --output results/runs/ner_demo --epochs 5
python -m src.ner.predict --model results/runs/ner_demo/model --text "Avery Example works as Data Analyst."
```

## Reproduce on the course data

Download or copy authorized course datasets locally as described in [data/README.md](data/README.md). Do not upload real personal resume records or trained resume models to the repository.

```bash
python -m src.ner.train --data-dir data/ner --output results/runs/ner --epochs 20
python -m src.pos.train --data-dir data/pos --output results/runs/pos --glove data/embeddings/glove.6B.100d.txt --epochs 20
```

For a single original DataTurks file rather than supplied train/test splits:

```bash
python -m src.ner.train --source "data/ner/Entity Recognition in Resumes.json" --output results/runs/ner
```

The revised protocol uses train-only vocabularies, deduplicated splits, exact document-local NER scoring, padding-safe recurrent processing, and validation selection. The resulting scores will not necessarily reproduce the original numbers. See [methodology](docs/methodology.md) and [results provenance](results/README.md).

## Repository

| Directory | Contents |
|---|---|
| `src/ner/` | Resume preparation, training, exact evaluation, inference |
| `src/pos/` | POS preparation, baseline, GRU/BiGRU, evaluation, inference |
| `notebooks/` | Three executable walkthroughs and archived original code |
| `data/` | Data setup instructions and synthetic demonstration files |
| `models/pos_demo/` | Trained synthetic POS checkpoints and metadata |
| `results/` | Historical metrics, demo measurements, plots and validation record |
| `docs/` | Methodology and limitations |
| `tests/` | Automated unit and smoke tests |

The original course handout and student report are not redistributed. The source notebooks are included as archived code with historical outputs removed; the original metrics and known errors are documented separately.
