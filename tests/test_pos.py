from pathlib import Path
import pytest
import torch
from src.pos.baseline import MostFrequentTagger
from src.pos.preprocessing import load_splits, vocabularies, load_sentences
from src.pos.models import GRUPoSTagger, embedding_matrix, POSDataset, collate, IGNORE
from src.pos.evaluation import metrics


def test_frequency_and_fallback():
    baseline=MostFrequentTagger().fit([(["test","test","test"],["NN","VB","NN"])])
    assert baseline.predict(["test","other"])==["NN","NN"]


def test_validate_json(tmp_path):
    p=tmp_path/"bad.jsonl"
    p.write_text('{"words":["one","two"],"labels":["NN"]}',encoding="utf-8")
    with pytest.raises(ValueError):
        load_sentences(p)


def test_demo_pos_split_and_vocabulary():
    s=load_splits("data/demo/pos")
    assert [len(s[k]) for k in ("train","val","test")]==[100,20,24]
    words,tags=vocabularies(s["train"])
    assert words["<PAD>"]==0 and words["<UNK>"]==1
    assert all(t in tags for _,seq in s["train"] for t in seq)


def test_padding_and_unknown_labels():
    rows=[(["a","b"],["NN","VB"]),(["a"],["NN"])]
    ds=POSDataset(rows,{"<PAD>":0,"<UNK>":1,"a":2},{"NN":0})
    w,c,t,lengths,_,raw=collate([ds[0],ds[1]])
    assert lengths.tolist()==[2,1]
    assert t.tolist()==[[0,IGNORE],[0,IGNORE]]
    assert raw[0]==["NN","VB"] and w[1,1]==0


@pytest.mark.parametrize("bidirectional",[False,True])
def test_packed_sequence_padding_invariant(bidirectional):
    matrix,_=embedding_matrix({"<PAD>":0,"<UNK>":1,"a":2},8)
    model=GRUPoSTagger(matrix,3,hidden=5,layers=2,bidirectional=bidirectional)
    model.eval()
    with torch.no_grad():
        solo=model(torch.tensor([[2]]),torch.tensor([[0.]]),torch.tensor([1]))
        padded=model(torch.tensor([[2,0],[2,2]]),torch.zeros(2,2),torch.tensor([1,2]))
    assert torch.allclose(solo[0,0],padded[0,0],atol=1e-6)


def test_metric_mismatch():
    with pytest.raises(ValueError):
        metrics(["NN"],[])


def test_model_checkpoint_inference(tmp_path):
    from src.pos.train import train
    from src.pos.predict import predict
    result=train("data/demo/pos",tmp_path,epochs=1,embedding_dim=8,hidden=8,batch_size=32)
    assert set(result["models"])=={"baseline","gru","bigru"}
    for model in result["models"]:
        assert result["models"][model]["test"]["tokens"]==result["splits"]["test"]["tokens"]
        pred=predict(tmp_path,model,["The","analyst","reads"])
        assert len(pred)==3
