import csv
import multiprocessing as mp

from matcher.utils.parse_tsv import Comparison

_scorer_cls = None
_threshold = None


def _init_worker(scorer_cls, threshold, vectors):
    """Runs once when each worker process starts"""
    global _scorer_cls, _threshold
    _scorer_cls = scorer_cls
    _threshold = threshold
    if vectors is not None:
        scorer_cls.vectors = vectors


def _score_chunk(rows):
    """Score one chunk of (name1, name2, label) rows inside a worker"""
    out = []
    for name1, name2, label in rows:
        scorer = _scorer_cls(name1, name2, _threshold)
        out.append(Comparison(name1, name2, scorer.score(name1, name2), int(label)))
    return out


def _read_rows(path):
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        yield from reader


def _chunked(rows, size):
    chunk = []
    for row in rows:
        chunk.append(row)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def parallel_comparisons(path, scorer_cls, threshold, workers, chunk_size=5000):
    """Yield Comparison objects in file order, scored across `workers` processes"""
    vectors = getattr(scorer_cls, "vectors", None)
    with mp.Pool(workers, initializer=_init_worker,
                 initargs=(scorer_cls, threshold, vectors)) as pool:
        for chunk in pool.imap(_score_chunk, _chunked(_read_rows(path), chunk_size)):
            yield from chunk