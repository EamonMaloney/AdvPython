# Fuzzy Name Matcher

Scores how similar two names are (0 to 1) and decides whether they refer to the
same person. 

Four scoring methods are included:

| Method        | `-s` option   | Idea                                              |
|---------------|---------------|---------------------------------------------------|
| Exact match   | `exact`       | 1 if the names are identical, else 0              |
| Jaccard       | `jaccard`     | Shared letters ÷ all distinct letters             |
| Levenshtein   | `levenshtein` | 1 − edits needed ÷ length of the longer name      |
| TF-IDF cosine | `tfidf`       | Cosine similarity of character n-gram vectors     |

## Setup

```bash
conda env create -f environment.yml
conda activate matcher
pip install -e .
```

Place `queries.tsv` and `annotated-index.tsv` (from Canvas) in `data/`.

## Usage

Run everything from the project root.

**1. Split the data** (80/20 by person; keeps all matches + 10% of non-matches, seed 42):

```bash
python -m matcher.bin.main -f data/annotated-index.tsv --split
```

**2. Find the best threshold on the training set** (saves a plot to `plots/`):

```bash
python -m matcher.bin.main -f data/annotated-index-train.tsv -s tfidf --tune
```

**3. Evaluate on the test set:**

```bash
python -m matcher.bin.main -f data/annotated-index-test.tsv -s tfidf -t 0.351 -e
```

**4. Print the matched pairs:**

```bash
python -m matcher.bin.main -f data/annotated-index-test.tsv -s tfidf -t 0.351 -p
```

### Options

| Flag | Meaning |
|------|---------|
| `-f`, `--file` | Input tsv (name1, name2, label) — required |
| `-s`, `--scorer` | `exact`, `jaccard`, `levenshtein`, or `tfidf` |
| `-t`, `--threshold` | Score needed to count as a match (default 0.5) |
| `-e`, `--evaluate` | Print precision, recall, and F1 |
| `-p`, `--print` | Print matches as (name1, name2, score, method) |
| `-o`, `--output` | Where to save scored pairs (default `data/results-<scorer>-<file>.tsv`) |
| `--tune` | Plot precision/recall vs. threshold and report the best threshold |
| `--split` | Split the file into train/test and exit |
| `--ngram-range MIN MAX` | Character n-gram range for `tfidf` (1–4, default `1 4`) |

## Results (test set)

| Method        | Threshold | Precision | Recall | F1    |
|---------------|-----------|-----------|--------|-------|
| Exact match   | —         | 1.000     | 0.100  | 0.182 |
| Jaccard       | 0.778     | ?         | ?      | ?     |
| Levenshtein   | 0.511     | 0.650     | 0.419  | 0.510 |
| TF-IDF cosine | 0.351     | 0.790     | 0.681  | 0.732 |

See `discussion.md` for analysis and plots.

## Tests

```bash
pytest -v
```

## Logs

Each run appends timestamped progress and results to `logs.txt` in the project root.

## Project structure

```
data/                  input data and train/test splits
matcher/
    name_matcher.py    NameMatchScorer interface and the four scorers
    bin/main.py        command-line entry point
    utils/parse_tsv.py tsv iterator, train/test split, results writer
    eval/eval.py       precision/recall/F1 and threshold tuning
tests/                 pytest tests and test names
plots/                 precision/recall vs. threshold plots
discussion.md          answers to the assignment questions
```