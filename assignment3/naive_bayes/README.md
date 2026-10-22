# Naive Bayes Classifier

A multinomial Naive Bayes text classifier with Lidstone smoothing, packaged
as a Python project. It trains on labeled speeches (Kennedy and Johnson) and
predicts the author of unlabeled speeches.

## Installation

```
conda activate dsan5400
pip install -e .
```

## Usage

From the project root, pass the data directory (which contains `kennedy/`,
`johnson/`, and `unlabeled/` subfolders):

```
python -m nb.bin.main -f data
```

This builds the DataFrames, trains the model, and prints a prediction for
each unlabeled document (0 = Kennedy, 1 = Johnson).

## Tests

```
pytest tests/
```

The tests use the worked example from Jurafsky & Martin (Appendix B) to check
the priors, the likelihoods, and that each class's likelihoods sum to 1.

## Project structure

- `nb/nb.py`: the `NaiveBayes` class with `train` and `test` methods
- `nb/utils/load_data.py`: builds DataFrames from the raw text files
- `nb/bin/main.py`: command-line interface
- `tests/`: unit tests and test data