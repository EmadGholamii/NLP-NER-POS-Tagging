"""Extract entity spans from a text using a locally trained spaCy model."""
import argparse
import json


def predict(model_dir, text):
    import spacy
    doc = spacy.load(model_dir)(text)
    return [{"text": e.text, "start": e.start_char, "end": e.end_char, "label": e.label_} for e in doc.ents]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    a = p.parse_args()
    print(json.dumps(predict(a.model, a.text), indent=2, ensure_ascii=False))
