import argparse
import csv
import logging
import os
import time

from matcher.eval.eval import evaluate, tune_threshold
from matcher.name_matcher import (BpeTfidfScorer, ExactMatchScorer, JaccardScorer,
                                  LevenshteinScorer, TfidfScorer)
from matcher.utils.parallel import parallel_comparisons
from matcher.utils.parse_tsv import (TsvIterator, read_names,
                                     split_annotated_index, write_comparisons)

logger = logging.getLogger(__name__)

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs.txt")

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"),
                  logging.StreamHandler()],
    )

SCORERS = {
    "exact": ExactMatchScorer,
    "jaccard": JaccardScorer,
    "levenshtein": LevenshteinScorer,
    "tfidf": TfidfScorer,
    "bpe_tfidf": BpeTfidfScorer,
}


def parse_args():
    p = argparse.ArgumentParser(description="Fuzzy name matching")
    p.add_argument("-f", "--file", required=True,
                   help="tsv with columns name1, name2, label")
    p.add_argument("-s", "--scorer", choices=SCORERS, default="exact",
                   help="scoring algorithm")
    p.add_argument("-t", "--threshold", type=float, default=0.5,
                   help="score >= threshold counts as a match")
    p.add_argument("-o", "--output", default=None,
                   help="where to write scored pairs (default: data/results-<scorer>.tsv)")
    p.add_argument("-e", "--evaluate", action="store_true",
                   help="print precision, recall, and F1")
    p.add_argument("-p", "--print", dest="print_results", action="store_true",
                   help="print predicted matches as (s, t, score, matcher)")
    p.add_argument("--split", action="store_true",
                   help="split --file into 80/20 train/test files and exit")
    p.add_argument("--tune", action="store_true",
                   help="plot precision/recall vs. threshold and report the best threshold")
    p.add_argument("--ngram-range", nargs=2, type=int, default=[1, 4],
                   metavar=("MIN", "MAX"),
                   help="character n-gram range for tfidf (default: 1 4)")
    p.add_argument("--bpe-merges", type=int, default=500,
                   help="number of BPE merges to learn for bpe_tfidf (default 500)")
    p.add_argument("--bpe-train-file", default="data/annotated-index-train.tsv",
                   help="file whose names BPE merges are learned from")
    p.add_argument("-w", "--workers", type=int, default=1,
                   help="number of processes for scoring (default 1 = no multiprocessing)")

    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()

    if args.split:
        n_train, n_test = split_annotated_index(
            args.file, "data/annotated-index-train.tsv",
            "data/annotated-index-test.tsv")
        print(f"Split {n_train} train / {n_test} test query names")
        return

    scorer_cls = SCORERS[args.scorer]
    stem = os.path.splitext(os.path.basename(args.file))[0]
    out = args.output or os.path.join("data", f"results-{args.scorer}-{stem}.tsv")

    if scorer_cls is BpeTfidfScorer:
        scorer_cls.fit(read_names(args.file), read_names(args.bpe_train_file), args.bpe_merges)
    elif hasattr(scorer_cls, "fit"):
        scorer_cls.fit(read_names(args.file), tuple(args.ngram_range))
    logger.info("Scoring %s with %s (threshold=%.3f, workers=%d)",
                args.file, scorer_cls.__name__, args.threshold, args.workers)
    start = time.time()
    if args.workers > 1:
        comparisons = parallel_comparisons(args.file, scorer_cls, args.threshold, args.workers)
    else:
        comparisons = TsvIterator(args.file, scorer_cls, args.threshold)
    write_comparisons(comparisons, out)
    logger.info("Finished scoring in %.1f s; results written to %s", time.time() - start, out)

    if args.print_results:
        with open(out, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if float(row["score"]) >= args.threshold:
                    print((row["name1"], row["name2"],
                           float(row["score"]), scorer_cls.__name__))

    if args.evaluate:
        for metric in ["precision", "recall", "f1"]:
            logger.info("%s: %.3f", metric, evaluate(out, metric, args.threshold))

    if args.tune:
        os.makedirs("plots", exist_ok=True)
        plot = os.path.join("plots", f"pr-threshold-{args.scorer}.png")
        t, f1 = tune_threshold(out, plot, title=f"{scorer_cls.__name__}: precision/recall vs. threshold")
        logger.info("Best threshold: %.3f (train F1 = %.3f); plot saved to %s", t, f1, plot)


if __name__ == "__main__":
    main()