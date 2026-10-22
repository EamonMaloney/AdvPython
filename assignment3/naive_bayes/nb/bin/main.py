import argparse

from nb.nb import NaiveBayes
from nb.utils.load_data import build_dataframe


def main():
    # (a) ask the user for an input directory
    parser = argparse.ArgumentParser(description="Naive Bayes Algorithm")
    parser.add_argument("-f", "--indir", required=True, help="Data directory")
    args = parser.parse_args()

    # (b) build the DataFrames from the text in the data subfolders
    training_df, test_df = build_dataframe(args.indir)

    # (c, d) estimate priors and likelihoods by training the model
    model = NaiveBayes()
    model.train(training_df)

    # (e) run the model on the unlabeled data
    predictions = model.test(test_df)

    # (f) print the predictions
    print("Predictions:", predictions)


if __name__ == "__main__":
    main()