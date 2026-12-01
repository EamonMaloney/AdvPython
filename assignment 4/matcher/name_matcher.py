import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
import logging

from matcher.utils.bpe import BPETokenizer

logger = logging.getLogger(__name__)

class NameMatchScorer:
    """Interface for scoring putative name matches"""

    def __init__(self, name1, name2, threshold=0.5):
        self.name1 = name1
        self.name2 = name2
        self.threshold = threshold

    def __str__(self):
        # TODO - fill in (see our work from corpora.py for an example)
        return self.__class__.__name__

    def __repr__(self):
        # TODO - fill in (see our work from corpora.py for an example)
        return (f"{self.__class__.__name__}(name1={self.name1!r}, "
                f"name2={self.name2!r}, threshold={self.threshold})")

    def score(self, name1, name2):
        pass

class ExactMatchScorer(NameMatchScorer):
    """1.0 if the names are identical, else 0.0"""

    def score(self, name1, name2):
        return 1.0 if name1 == name2 else 0.0

class JaccardScorer(NameMatchScorer):
    """Jaccard similarity between the character sets of two names"""

    def score(self, name1, name2):
        s = set(name1.lower().replace(" ", ""))
        t = set(name2.lower().replace(" ", ""))
        if not s and not t:
            return 1.0
        return len(s & t) / len(s | t)

class LevenshteinScorer(NameMatchScorer):
    """Levenshtein similarity: 1 - edit distance / length of the longer name"""

    def score(self, name1, name2):
        a, b = name1.lower(), name2.lower()
        longest = max(len(a), len(b))
        if longest == 0:
            return 1.0
        return 1 - Levenshtein.distance(a, b) / longest

class TfidfScorer(NameMatchScorer):
    """Cosine similarity between tf-idf vectors of character n-grams"""

    vectors = {}

    @classmethod
    def fit(cls, names, ngram_range=(1, 4)):
        """Learn tf-idf weights from names then store each name's vector"""
        lo, hi = ngram_range
        if not (1 <= lo <= hi <= 4):
            raise ValueError(
                f"ngram_range must satisfy 1 <= min <= max <= 4, got {ngram_range}")
        names = list(names)
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=ngram_range)
        matrix = vectorizer.fit_transform(names)
        cls.vectors = {name: matrix[i] for i, name in enumerate(names)}
        logger.info("Fitted tf-idf on %d names (ngram_range=%s)", len(names), ngram_range)

    def score(self, name1, name2):
        if name1 not in self.vectors or name2 not in self.vectors:
            raise ValueError("TfidfScorer.fit() must be called on these names first")
        return float(self.vectors[name1].multiply(self.vectors[name2]).sum())

class BpeTfidfScorer(TfidfScorer):
    """TF-IDF cosine over learned BPE subword tokens
    instead of fixed character n-grams. Inherits score() from TfidfScorer"""

    vectors = {}

    @classmethod
    def fit(cls, names, train_names, num_merges=500):
        tokenizer = BPETokenizer(num_merges).fit(train_names)
        names = list(names)
        vectorizer = TfidfVectorizer(analyzer=tokenizer.tokenize)
        matrix = vectorizer.fit_transform(names)
        cls.vectors = {name: matrix[i] for i, name in enumerate(names)}
        logger.info("Fitted BPE tf-idf on %d names (%d merges, vocabulary %d)",
                    len(names), num_merges, len(vectorizer.vocabulary_))