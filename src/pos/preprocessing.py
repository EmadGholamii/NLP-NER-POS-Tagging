"""Sentence-level JSONL loading, deduplication and deterministic splitting."""
import json
import random
from pathlib import Path


def load_sentences(path):
    raw = Path(path).read_text(encoding="utf-8-sig")
    records = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows = []
    for row in records:
        words, tags = row["words"], row["labels"]
        if not isinstance(words, list) or not isinstance(tags, list) or len(words) != len(tags) or not words:
            raise ValueError(f"Mismatched or empty words/labels in {path}")
        if not all(isinstance(w, str) and w for w in words):
            raise ValueError("Invalid word")
        if not all(isinstance(t, (str, int)) for t in tags):
            raise ValueError("Labels must be strings or integer IDs")
        rows.append((words, list(map(str, tags))))
    return rows


def unique(rows, seen):
    result = []
    for row in rows:
        key = tuple(w.casefold() for w in row[0])
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def load_splits(data_dir, seed=42, val_fraction=0.05):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    base = Path(data_dir)
    def locate(name):
        return next((base/(name+ext) for ext in (".jsonl", ".json") if (base/(name+ext)).is_file()), None)
    train_path, test_path = locate("train"), locate("test")
    if not train_path or not test_path:
        raise FileNotFoundError("Expected train.json[l] and test.json[l] in POS data directory")
    test = unique(load_sentences(test_path), set())
    seen = {tuple(w.casefold() for w in words) for words, _ in test}
    val_path = locate("val") or locate("validation")
    if val_path:
        val = unique(load_sentences(val_path), seen)
        train = unique(load_sentences(train_path), seen)
    else:
        train = unique(load_sentences(train_path), seen)
        random.Random(seed).shuffle(train)
        count = max(1, round(len(train)*val_fraction))
        val, train = train[:count], train[count:]
    if not all((train,val,test)):
        raise ValueError("All splits must be nonempty after deduplication")
    return {"train":train, "val":val, "test":test}


def vocabularies(train):
    words = {"<PAD>":0, "<UNK>":1}
    tags = {}
    for sentence, labels in train:
        for w in sentence:
            words.setdefault(w.lower(), len(words))
        for t in labels:
            tags.setdefault(t, len(tags))
    return words, tags
