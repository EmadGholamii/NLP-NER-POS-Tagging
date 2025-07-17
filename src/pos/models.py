"""Packed GRU/BiGRU sequence taggers with trainable embeddings and casing."""
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import Dataset

IGNORE = -100


class POSDataset(Dataset):
    def __init__(self, rows, word2idx, tag2idx):
        self.rows, self.words, self.tags = rows, word2idx, tag2idx

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        words, tags = self.rows[i]
        return (torch.tensor([self.words.get(w.lower(),1) for w in words], dtype=torch.long),
                torch.tensor([float(w[0].isupper()) for w in words]),
                torch.tensor([self.tags.get(t, IGNORE) for t in tags], dtype=torch.long),
                words, tags)


def collate(batch):
    words, casing, ids, raw_words, raw_tags = zip(*batch)
    lengths = torch.tensor([len(w) for w in words], dtype=torch.long)
    return (pad_sequence(words,batch_first=True,padding_value=0),
            pad_sequence(casing,batch_first=True,padding_value=0.0),
            pad_sequence(ids,batch_first=True,padding_value=IGNORE),
            lengths, raw_words, raw_tags)


def embedding_matrix(words, dimension=100, glove=None, seed=42):
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(len(words),dimension,generator=generator)*0.1
    matrix[0].zero_()
    matched = 0
    if glove:
        with open(glove, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) != dimension+1 or parts[0] not in words or words[parts[0]] == 0:
                    continue
                try:
                    vector = torch.tensor([float(v) for v in parts[1:]],dtype=torch.float32)
                except ValueError:
                    continue
                if torch.isfinite(vector).all():
                    matrix[words[parts[0]]] = vector
                    matched += 1
    return matrix, matched


class GRUPoSTagger(nn.Module):
    def __init__(self, matrix, tag_count, hidden=128, layers=2, bidirectional=False, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(matrix,freeze=False,padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(matrix.shape[1]+1,hidden,num_layers=layers,batch_first=True,
                          bidirectional=bidirectional,dropout=dropout if layers>1 else 0)
        self.output = nn.Linear(hidden*(2 if bidirectional else 1),tag_count)

    def forward(self, words, casing, lengths):
        x = torch.cat([self.dropout(self.embedding(words)),casing.unsqueeze(-1)],dim=-1)
        packed = pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        h,_ = self.gru(packed)
        h,_ = pad_packed_sequence(h,batch_first=True,total_length=words.shape[1])
        return self.output(self.dropout(h))


def class_weights(train, tag2idx):
    freqs = Counter(t for _,tags in train for t in tags)
    total = sum(freqs.values())
    return torch.tensor([total/(len(freqs)*freqs[tag]) for tag in tag2idx],dtype=torch.float32)
