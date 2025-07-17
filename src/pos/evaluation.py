"""Token-level reports, including frequent mistakes and OOV performance."""
from collections import Counter
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support


def metrics(y_true, y_pred, words=None, train_vocab=None):
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Expected nonempty, equal gold and prediction counts")
    p,r,f,_ = precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)
    confusions = Counter((g,p) for g,p in zip(y_true,y_pred) if g!=p)
    result = dict(accuracy=accuracy_score(y_true,y_pred),macro_precision=p,macro_recall=r,macro_f1=f,
                  tokens=len(y_true),per_label=classification_report(y_true,y_pred,output_dict=True,zero_division=0),
                  top_errors=[dict(gold=g,predicted=p,count=n) for (g,p),n in confusions.most_common(10)])
    if words is not None and train_vocab is not None:
        flags = [w.lower() not in train_vocab for w in words]
        if len(flags)!=len(y_true):
            raise ValueError("Word/prediction length mismatch")
        result["oov_tokens"] = sum(flags)
        result["oov_accuracy"] = sum(a==b and flag for a,b,flag in zip(y_true,y_pred,flags))/sum(flags) if any(flags) else None
    return result
