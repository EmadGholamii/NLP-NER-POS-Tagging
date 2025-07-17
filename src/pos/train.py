"""Compare frequency, GRU and BiGRU taggers on identical held-out splits."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .preprocessing import load_splits, vocabularies
from .baseline import MostFrequentTagger
from .models import POSDataset, collate, embedding_matrix, GRUPoSTagger, class_weights, IGNORE
from .evaluation import metrics


def evaluate(model, loader, id_to_tag, criterion, device, word2idx):
    model.eval()
    gold, predicted, words = [], [], []
    losses, batches = 0.0, 0
    with torch.no_grad():
        for w,c,t,lengths,raw_words,raw_tags in loader:
            w,c,t = w.to(device),c.to(device),t.to(device)
            logits = model(w,c,lengths)
            if (t!=IGNORE).any():
                losses += criterion(logits.reshape(-1,logits.shape[-1]),t.reshape(-1)).item()
                batches += 1
            indices = logits.argmax(-1).cpu().tolist()
            for size, wseq, gseq, pseq in zip(lengths.tolist(),raw_words,raw_tags,indices):
                gold.extend(gseq)
                predicted.extend(id_to_tag[i] for i in pseq[:size])
                words.extend(wseq)
    result = metrics(gold,predicted,words,word2idx)
    result["mean_batch_loss"] = losses/batches if batches else None
    return result


def train(data_dir, output, epochs=20, embedding_dim=100, hidden=128, layers=2,
          batch_size=32, learning_rate=0.001, seed=42, glove=None, device="cpu"):
    if epochs<1 or hidden<1 or layers<1 or batch_size<1:
        raise ValueError("Model and training sizes must be positive")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device=="cpu":
        torch.set_num_threads(min(2,torch.get_num_threads()))
    splits = load_splits(data_dir,seed)
    words,tags = vocabularies(splits["train"])
    inv = {i:t for t,i in tags.items()}
    config = dict(embedding_dim=embedding_dim,hidden=hidden,layers=layers,dropout=0.3,
                  epochs=epochs,batch_size=batch_size,learning_rate=learning_rate,seed=seed)
    matrix,matched = embedding_matrix(words,embedding_dim,glove,seed)
    result = dict(dataset="synthetic demo" if Path(data_dir).parent.name=="demo" else "user-provided POS corpus",
                  config=config,embedding_source="local GloVe" if glove else "random trainable",
                  matched_vectors=matched,vocab_size=len(words),tag_count=len(tags),
                  splits={k:dict(sentences=len(v),tokens=sum(len(w) for w,_ in v)) for k,v in splits.items()},
                  models={})
    baseline = MostFrequentTagger().fit(splits["train"])
    for split in ("val","test"):
        gold,pred,raw = [],[],[]
        for sentence,labels in splits[split]:
            gold.extend(labels)
            pred.extend(baseline.predict(sentence))
            raw.extend(sentence)
        result["models"].setdefault("baseline",{})[split] = metrics(gold,pred,raw,words)
    (output/"baseline.json").write_text(json.dumps(dict(mapping=baseline.mapping,default=baseline.default),indent=2),encoding="utf-8")
    criterion = nn.CrossEntropyLoss(weight=class_weights(splits["train"],tags).to(device),ignore_index=IGNORE)
    for name,bidir in (("gru",False),("bigru",True)):
        torch.manual_seed(seed)
        loaders = {k:DataLoader(POSDataset(v,words,tags),batch_size=batch_size,shuffle=k=="train",
                                collate_fn=collate,generator=torch.Generator().manual_seed(seed)) for k,v in splits.items()}
        model = GRUPoSTagger(matrix.clone(),len(tags),hidden,layers,bidir,config["dropout"]).to(device)
        opt = torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=1e-5)
        best,history = -1.0,[]
        for epoch in range(1,epochs+1):
            model.train()
            for w,c,t,lengths,_,_ in loaders["train"]:
                w,c,t = w.to(device),c.to(device),t.to(device)
                opt.zero_grad()
                logits = model(w,c,lengths)
                loss = criterion(logits.reshape(-1,len(tags)),t.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
                opt.step()
            val = evaluate(model,loaders["val"],inv,criterion,device,words)
            history.append(dict(epoch=epoch,macro_f1=val["macro_f1"],accuracy=val["accuracy"],loss=val["mean_batch_loss"]))
            print(f"{name} epoch {epoch:02d}: validation macro F1 {val['macro_f1']:.4f}")
            if val["macro_f1"]>best:
                best,best_epoch = val["macro_f1"],epoch
                torch.save(model.state_dict(),output/f"{name}.pt")
        model.load_state_dict(torch.load(output/f"{name}.pt",map_location=device,weights_only=True))
        result["models"][name] = dict(best_epoch=best_epoch,history=history,
                                     val=evaluate(model,loaders["val"],inv,criterion,device,words),
                                     test=evaluate(model,loaders["test"],inv,criterion,device,words))
    metadata = dict(word2idx=words,tag2idx=tags,config=config)
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    (output/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--embedding-dim",type=int,default=100)
    p.add_argument("--hidden",type=int,default=128)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--learning-rate",type=float,default=0.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--glove",help="Local GloVe text vectors; no automatic download")
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    a=p.parse_args()
    train(**vars(a))


if __name__=="__main__":
    main()
