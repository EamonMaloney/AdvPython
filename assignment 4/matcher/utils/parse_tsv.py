import abc
import csv
import collections.abc
import dataclasses
import random
import logging

from matcher.name_matcher import NameMatchScorer

logger = logging.getLogger(__name__)

@dataclasses.dataclass
class Comparison:
    """Class representing two names and their similarity"""
    name1: str
    name2: str
    score: float = 0.0
    label: int = 0


class DocIterator(abc.ABC, collections.abc.Iterator):
    def __str__(self):
        return self.__class__.__name__


class TsvIterator(DocIterator):
    """Iterator to iterate over tsv-formatted documents"""

    def __init__(self, path, scorer_cls=NameMatchScorer, threshold=0.5):  # CHANGED
        self.path = path
        self.scorer_cls = scorer_cls
        self.threshold = threshold
        self.fp = open(self.path, encoding="utf-8")
        self.reader = csv.reader(self.fp, delimiter='\t')
        next(self.reader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            row = next(self.reader)
            scorer = self.scorer_cls(row[0], row[1], self.threshold)
            return Comparison(row[0], row[1],
                              scorer.score(row[0], row[1]), int(row[2]))
        except StopIteration:
            self.fp.close()
            raise


def write_comparisons(comparisons, out_path, log_every=50_000):
    """Stream Comparison objects to a results tsv"""
    n = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["name1", "name2", "score", "label"])
        for n, c in enumerate(comparisons, start=1):
            writer.writerow([c.name1, c.name2, c.score, c.label])
            if n % log_every == 0:
                logger.info("Scored %d pairs so far", n)
    logger.info("Scored %d pairs in total", n)
    return n


def split_annotated_index(path, train_path, test_path,
                          train_frac=0.8, sample_frac=0.1, seed=42):
    """Split by unique query name then sample rows

    Keeps  positive pairs and a sample_frac of negative pairs
    """
    queries = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if row[0] not in seen:
                seen.add(row[0])
                queries.append(row[0])

    n_train = int(len(queries) * train_frac)
    train_queries = set(queries[:n_train])

    rng = random.Random(seed)
    with open(path, encoding="utf-8") as f, \
         open(train_path, "w", encoding="utf-8", newline="") as ftr, \
         open(test_path, "w", encoding="utf-8", newline="") as fte:
        w_train = csv.writer(ftr, delimiter="\t")
        w_test = csv.writer(fte, delimiter="\t")
        w_train.writerow(["name1", "name2", "label"])
        w_test.writerow(["name1", "name2", "label"])
        for row in csv.reader(f, delimiter="\t"):
            if row[2] == "0" and rng.random() >= sample_frac:
                continue
            (w_train if row[0] in train_queries else w_test).writerow(row)

    return n_train, len(queries) - n_train

def read_names(path):
    """Return the set of all unique names in a name1/name2/label tsv"""
    names = set()
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for row in reader:
            names.add(row[0])
            names.add(row[1])
    return names