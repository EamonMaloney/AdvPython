import collections
import logging

logger = logging.getLogger(__name__)

SPACE = "_"


class BPETokenizer:
    """Learns subword tokens by repeatedly merging the most frequent adjacent
    pair of symbols, then encodes new names by applying those
    merges in the order they were learned"""

    def __init__(self, num_merges=500):
        self.num_merges = num_merges
        self.ranks = {}
        self._cache = {}

    @staticmethod
    def _words(name):
        return [SPACE + w for w in name.lower().split()]

    @staticmethod
    def _merge(symbols, pair):
        """Replace every adjacent occurrence of pair with one merged symbol"""
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)

    def fit(self, names):
        """Learn num_merges merges from a collection of training names"""
        counts = collections.Counter(
            tuple(w) for name in sorted(names) for w in self._words(name))
        for i in range(self.num_merges):
            pairs = collections.Counter()
            for symbols, count in counts.items():
                for pair in zip(symbols, symbols[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))
            self.ranks[best] = i
            counts = {self._merge(s, best) if best[0] in s else s: c
                      for s, c in counts.items()}
            if (i + 1) % 100 == 0:
                logger.info("Learned %d BPE merges (latest: %s + %s)", i + 1, *best)
        return self

    def encode_word(self, word):
        """Apply learned merges, earliest-learned first"""
        if word not in self._cache:
            symbols = list(word)
            while len(symbols) > 1:
                rank, i = min((self.ranks.get(p, float("inf")), i)
                              for i, p in enumerate(zip(symbols, symbols[1:])))
                if rank == float("inf"):
                    break
                symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
            self._cache[word] = symbols
        return self._cache[word]

    def tokenize(self, name):
        """Turn a full name into its list of BPE tokens"""
        return [tok for w in self._words(name) for tok in self.encode_word(w)]