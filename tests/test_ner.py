from collections import Counter
import pytest
from src.ner.preprocessing import repair_span, clean_record, nonoverlapping, prepare_splits
from src.ner.evaluation import entity_metrics, token_report


def test_inclusive_offsets_and_whitespace():
    assert repair_span("  Ada Example  ",0,14,"Ada Example")== (2,13)
    assert repair_span("X Ada Example",0,10,"Ada Example") == (2,13)


def test_ambiguous_nearby_repair_rejected():
    assert repair_span("Ada x Ada",3,5,"Ada") is None


def test_longest_overlap_and_duplicate():
    assert nonoverlapping([(0,3,"Name"),(0,8,"College Name"),(0,8,"College Name"),(9,10,"Skills")]) == [(0,8,"College Name"),(9,10,"Skills")]


def test_negative_documents_retained():
    assert clean_record({"content":"No labels here.","annotation":[]},Counter())==("No labels here.",[])


def test_entity_counts_are_document_local():
    a=(0,3,"Name")
    b=(5,8,"Name")
    c=(9,12,"Name")
    report=entity_metrics([[a,b],[a]],[[a,c],[a]])
    counts=report["per_label"]["Name"]
    assert counts["tp"]==2 and counts["fp"]==1 and counts["fn"]==1
    assert counts["f1"]==pytest.approx(2/3)


def test_bio_and_coarse_metrics():
    report=token_report(["B-Name","I-Name","O"],["B-Name","B-Name","O"])
    assert report["bio"]["B-Name"]["f1-score"] < 1
    assert report["entity_type"]["Name"]["f1-score"]==1


def test_demo_ner_split():
    splits, stats=prepare_splits("data/demo/ner")
    assert stats["retained_documents"]=={"train":36,"val":12,"test":12}
    assert all(len(ents)==6 for rows in splits.values() for _,ents in rows)


def test_spacy_alignment():
    spacy=pytest.importorskip("spacy")
    from src.ner.preprocessing import to_docs
    docs,stats=to_docs(spacy.blank("en"),[("Ada Example",[(0,11,"Name")])])
    assert len(docs)==1 and docs[0].ents[0].text=="Ada Example"
    assert stats["entities"]==1
