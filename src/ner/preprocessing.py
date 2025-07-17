"""Read DataTurks JSONL annotations, repair spans and avoid split leakage."""
from collections import Counter
import json
import re
import random
from pathlib import Path

LABELS = ("College Name", "Location", "Designation", "Email Address", "Name", "Skills")


def document_key(text):
    return " ".join(text.casefold().split())


def repair_span(text, start, end_inclusive, target, window=20):
    """Convert inclusive offsets to an exact, whitespace-trimmed half-open span.

    Nearby repairs must be unambiguous: an equal-distance tie is rejected.
    """
    target = target.strip()
    if not target or not isinstance(start, int) or not isinstance(end_inclusive, int):
        return None
    end = end_inclusive + 1
    if 0 <= start < end <= len(text) and text[start:end].strip() == target:
        left = start + len(text[start:end]) - len(text[start:end].lstrip())
        return left, left + len(target)
    lo, hi = max(0, start - window), min(len(text), end + window)
    if lo >= hi:
        return None
    hits = [lo + m.start() for m in re.finditer(r"(?=" + re.escape(target) + r")", text[lo:hi])]
    hits.sort(key=lambda i: abs(i - start))
    if not hits or (len(hits) > 1 and abs(hits[0] - start) == abs(hits[1] - start)):
        return None
    return hits[0], hits[0] + len(target)


def nonoverlapping(spans):
    selected = []
    for s, e, label in sorted(set(spans), key=lambda x: (-(x[1]-x[0]), x[0], x[2])):
        if all(e <= a or s >= b for a, b, _ in selected):
            selected.append((s, e, label))
    return sorted(selected)


def clean_record(record, stats):
    text = record["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Resume content must be nonempty text")
    spans = []
    for ann in record.get("annotation") or []:
        labels = ann.get("label") or []
        if isinstance(labels, str):
            labels = [labels]
        for point in ann.get("points") or []:
            for label in labels:
                if label not in LABELS:
                    stats["excluded_label"] += 1
                    continue
                stats["target_annotations"] += 1
                start, end = point.get("start"), point.get("end")
                fixed = repair_span(text, start, end, point.get("text") or "")
                if fixed is None:
                    stats["unresolved"] += 1
                    continue
                if fixed != (start, end+1):
                    stats["repaired_or_trimmed"] += 1
                spans.append((*fixed, label))
    selected = nonoverlapping(spans)
    stats["overlap_or_duplicate_removed"] += len(spans) - len(selected)
    stats["kept_spans"] += len(selected)
    stats["documents"] += 1
    return text, selected


def read_records(path):
    rows = []
    stats = Counter()
    with Path(path).open(encoding="utf-8-sig") as f:
        # Both the original JSON-lines file and a JSON array are supported.
        raw = f.read()
    records = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]
    for row in records:
        rows.append(clean_record(row, stats))
    return rows, dict(stats)


def deduplicate(rows, seen):
    unique = []
    for row in rows:
        key = document_key(row[0])
        if key not in seen:
            unique.append(row)
            seen.add(key)
    return unique


def prepare_splits(data_dir=None, source=None, seed=42):
    """Prefer provided train/test splits; random split only with explicit source."""
    rng = random.Random(seed)
    stats = {}
    if source:
        rows, stats["source"] = read_records(source)
        rows = deduplicate(rows, set())
        rng.shuffle(rows)
        if len(rows) < 3:
            raise ValueError("At least three unique documents are required")
        n_test = max(1, round(len(rows)*0.1))
        n_val = max(1, round(len(rows)*0.1))
        train, val, test = rows[n_test+n_val:], rows[n_test:n_test+n_val], rows[:n_test]
        stats["split_protocol"] = "deduplicated random 80/10/10 (approximate)"
    else:
        base = Path(data_dir)
        def find(prefix):
            return next((base/(prefix+ext) for ext in (".jsonl", ".json") if (base/(prefix+ext)).exists()), None)
        train_path, test_path, val_path = find("train"), find("test"), find("val")
        if train_path is None or test_path is None:
            raise FileNotFoundError("Expected train.json[l] and test.json[l] in NER data directory")
        train, stats["train"] = read_records(train_path)
        test, stats["test"] = read_records(test_path)
        # Preserve held-out test membership; remove matching training documents.
        test = deduplicate(test, set())
        seen = {document_key(row[0]) for row in test}
        if val_path:
            val, stats["val"] = read_records(val_path)
            val = deduplicate(val, seen)
            train = deduplicate(train, seen)
        else:
            train = deduplicate(train, seen)
            rng.shuffle(train)
            n_val = max(1, round(len(train)*0.1))
            val, train = train[:n_val], train[n_val:]
        stats["split_protocol"] = "provided test; provided validation or held out from train"
    if not all((train, val, test)):
        raise ValueError("All three splits must be nonempty after deduplication")
    stats["retained_documents"] = dict(train=len(train), val=len(val), test=len(test))
    return {"train": train, "val": val, "test": test}, stats


def to_docs(nlp, rows):
    docs, stats = [], Counter()
    for text, entities in rows:
        doc = nlp.make_doc(text)
        spans = []
        for s, e, label in entities:
            span = doc.char_span(s, e, label=label, alignment_mode="strict")
            if span is None:
                stats["unaligned_dropped"] += 1
                # Do not silently contract offsets or turn a labeled span
                # into negative supervision: skip the affected document.
                break
            spans.append(span)
        else:
            doc.ents = spans
            docs.append(doc)
            stats["documents"] += 1
            stats["entities"] += len(spans)
            continue
        stats["documents_dropped"] += 1
    return docs, dict(stats)
