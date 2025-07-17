"""Predict tags from a saved, locally trained recurrent checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from .models import GRUPoSTagger


def predict(run_dir, model_name, words):
    if model_name not in ("baseline","gru","bigru"):
        raise ValueError("Unknown model")
    if not words:
        return []
    path = Path(run_dir)
    if model_name=="baseline":
        m=json.loads((path/"baseline.json").read_text(encoding="utf-8"))
        return list(zip(words,[m["mapping"].get(w,m["default"]) for w in words]))
    m=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    cfg,vocab,tags=m["config"],m["word2idx"],m["tag2idx"]
    net=GRUPoSTagger(torch.zeros(len(vocab),cfg["embedding_dim"]),len(tags),cfg["hidden"],cfg["layers"],model_name=="bigru",cfg["dropout"])
    net.load_state_dict(torch.load(path/f"{model_name}.pt",map_location="cpu",weights_only=True))
    net.eval()
    with torch.no_grad():
        ids=torch.tensor([[vocab.get(w.lower(),1) for w in words]])
        casing=torch.tensor([[float(w[0].isupper()) for w in words]])
        pred=net(ids,casing,torch.tensor([len(words)])).argmax(-1)[0].tolist()
    inv={i:t for t,i in tags.items()}
    return list(zip(words,[inv[i] for i in pred]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True)
    p.add_argument("--model",choices=["baseline","gru","bigru"],default="bigru")
    p.add_argument("words",nargs="+")
    a=p.parse_args()
    print(json.dumps(predict(a.run_dir,a.model,a.words),indent=2,ensure_ascii=False))
