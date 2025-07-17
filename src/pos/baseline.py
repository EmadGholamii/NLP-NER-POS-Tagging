"""Most-frequent tag baseline, with a train-only fallback for unknown words."""
from collections import Counter, defaultdict


class MostFrequentTagger:
    def fit(self, train):
        counts = defaultdict(Counter)
        overall = Counter()
        for words, tags in train:
            for w, t in zip(words, tags):
                counts[w][t] += 1
                overall[t] += 1
        if not overall:
            raise ValueError("Empty training data")
        self.mapping = {w: c.most_common(1)[0][0] for w,c in counts.items()}
        self.default = overall.most_common(1)[0][0]
        return self

    def predict(self, words):
        return [self.mapping.get(w,self.default) for w in words]
