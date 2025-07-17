"""Train an English spaCy NER pipeline and select by validation micro F1."""
import argparse
import json
import random
from pathlib import Path
from .preprocessing import LABELS, prepare_splits, to_docs
from .evaluation import evaluate


def train(data_dir, output, source=None, epochs=20, seed=42, dropout=0.2):
    import spacy
    from spacy.training import Example
    from spacy.tokens import DocBin
    from spacy.util import minibatch, compounding
    if epochs < 1:
        raise ValueError("epochs must be positive")
    random.seed(seed)
    spacy.util.fix_random_seed(seed)
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    for label in LABELS:
        ner.add_label(label)
    splits, stats = prepare_splits(data_dir, source, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    docs = {}
    stats["alignment"] = {}
    for split, rows in splits.items():
        docs[split], stats["alignment"][split] = to_docs(nlp, rows)
        if not docs[split]:
            raise ValueError(f"No aligned documents remain in {split}")
        db = DocBin()
        for doc in docs[split]:
            db.add(doc)
        db.to_disk(output / f"{split}.spacy")
    if not any(d.ents for d in docs["train"]):
        raise ValueError("Training data has no aligned annotations")
    examples = [Example(nlp.make_doc(d.text), d) for d in docs["train"]]
    optimizer = nlp.initialize(get_examples=lambda: examples)
    best_f1 = -1.0
    history = []
    for epoch in range(1, epochs+1):
        random.shuffle(examples)
        losses = {}
        for batch in minibatch(examples, size=compounding(4.0, 32.0, 1.5)):
            nlp.update(batch, drop=dropout, losses=losses, sgd=optimizer)
        val = evaluate(nlp, docs["val"])["entity"]["micro"]
        row = dict(epoch=epoch, loss=float(losses.get("ner", 0)), validation=val)
        history.append(row)
        print(f"Epoch {epoch:02d}: validation micro F1 {val['f1']:.4f}")
        if val["f1"] > best_f1:
            best_f1, best_epoch = val["f1"], epoch
            nlp.to_disk(output/"model")
    selected = spacy.load(output/"model")
    metrics = dict(dataset="synthetic demo" if data_dir and Path(data_dir).parent.name=="demo" and not source else "user-provided resumes",
                   seed=seed, preprocessing=stats, best_epoch=best_epoch, history=history,
                   validation=evaluate(selected, docs["val"]), test=evaluate(selected, docs["test"]))
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-dir")
    group.add_argument("--source", help="Single DataTurks file; derive deterministic splits")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dropout", type=float, default=0.2)
    a = p.parse_args()
    train(a.data_dir, a.output, a.source, a.epochs, a.seed, a.dropout)


if __name__ == "__main__":
    main()
