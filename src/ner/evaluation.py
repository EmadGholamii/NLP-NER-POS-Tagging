"""Strict document-local entity matching and token-level evaluation."""
from collections import Counter
from sklearn.metrics import classification_report
from .preprocessing import LABELS


def scores(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.0,
                support=tp+fn, tp=tp, fp=fp, fn=fn)


def entity_metrics(gold_documents, pred_documents, labels=LABELS):
    """Compute each instance, not merely whether a document contains a TP."""
    if len(gold_documents) != len(pred_documents):
        raise ValueError("Gold and predicted document counts differ")
    counts = {label: Counter() for label in labels}
    for gold, pred in zip(gold_documents, pred_documents):
        g, p = set(gold), set(pred)
        for key, spans in (("tp", g & p), ("fp", p - g), ("fn", g - p)):
            for _, _, label in spans:
                if label not in counts:
                    raise ValueError(f"Unknown entity label: {label}")
                counts[label][key] += 1
    per_label = {label: scores(c["tp"], c["fp"], c["fn"]) for label, c in counts.items()}
    total = sum(counts.values(), Counter())
    return {"per_label": per_label, "micro": scores(total["tp"], total["fp"], total["fn"]),
            "macro": {k: sum(x[k] for x in per_label.values())/len(per_label) for k in ("precision", "recall", "f1")}}


def token_report(gold_tags, pred_tags):
    if len(gold_tags) != len(pred_tags):
        raise ValueError("Token counts differ")
    bio = [f"{p}-{l}" for l in LABELS for p in ("B","I")] + ["O"]
    coarse = lambda tags: [t[2:] if t != "O" else t for t in tags]
    return {
        "bio": classification_report(gold_tags, pred_tags, labels=bio, output_dict=True, zero_division=0),
        "entity_type": classification_report(coarse(gold_tags), coarse(pred_tags), labels=list(LABELS)+["O"], output_dict=True, zero_division=0),
    }


def evaluate(nlp, docs):
    gold, predicted = [], []
    gold_tags, pred_tags = [], []
    for ref, pred in zip(docs, nlp.pipe(d.text for d in docs)):
        if [(t.idx, t.text) for t in ref] != [(t.idx, t.text) for t in pred]:
            raise ValueError("Reference and prediction tokenization differ")
        gold.append([(e.start_char, e.end_char, e.label_) for e in ref.ents])
        predicted.append([(e.start_char, e.end_char, e.label_) for e in pred.ents])
        gold_tags.extend(f"{t.ent_iob_}-{t.ent_type_}" if t.ent_iob_ in ("B","I") else "O" for t in ref)
        pred_tags.extend(f"{t.ent_iob_}-{t.ent_type_}" if t.ent_iob_ in ("B","I") else "O" for t in pred)
    return {"entity": entity_metrics(gold, predicted), "token": token_report(gold_tags, pred_tags)}
