import numpy as np

class NaiveBayes:

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.vocabulary = {}

    def train(self, df):
        """
        Takes as input a pandas DataFrame containing Federalist
        files text to determine priors and likelihoods
        :param df: a pandas DataFrame
        :return: two numpy arrays for the priors and likelihoods
        """
        # TODO Create a dictionary that maps whitespace-separated tokens in the
        #  file to a unique index. Also, create variables for the number of
        #  documents and the number of classes. Use df.shape for the vocabulary
        #  and the nunique() method for the number of classes
        self.vocabulary = {}
        for w in df["text"]:
            for word in w.split():
                if word not in self.vocabulary:
                    self.vocabulary[word] = len(self.vocabulary)
        n_docs = df.shape[0]

        n_classes = df["author"].nunique(dropna=True)

        # TODO Compute the priors
        self.priors = (df["author"].value_counts().sort_index() / n_docs).to_numpy()


        # TODO Create a matrix containing all 0s called training_matrix of size
        #  (n_docs, len(vocabulary)), then fill it with the counts of each word
        #  for each document. This is the bag-of-words matrix for all the documents
        training_matrix = np.zeros(shape=(n_docs, len(self.vocabulary)))
        for row, doc in enumerate(df["text"]):
            for word in doc.split():
                index = self.vocabulary[word]
                training_matrix[row, index] += 1

        # TODO Get word counts for both classes
        word_counts_per_class = np.zeros(shape=(n_classes, len(self.vocabulary)))
        for c in range(n_classes):
            class_rows = training_matrix[df["author"] == c]
            word_counts_per_class[c] = class_rows.sum(axis=0)
        # TODO Initialize a matrix to store the likelihoods
        self.likelihoods = np.zeros(shape=(n_classes, len(self.vocabulary)))

        # TODO Then fill it in using Lidstone smoothing
        for c in range(n_classes):
            total_words_in_class = word_counts_per_class[c].sum()
            self.likelihoods[c] = (word_counts_per_class[c] + self.alpha) / (total_words_in_class + self.alpha * len(self.vocabulary))
        #return vocabulary, priors, likelihoods


    def test(self, df):
        """
        Takes as input a pandas DataFrame representing the disputed Federalist
        Papers and returns predictions for every text document
        :param df: a pandas DataFrame
        :return: a numpy array of predictions
        """
        class_predictions = []
        for text in df["text"]:
            test_vector = np.zeros(shape=(len(self.vocabulary)))
            # TODO Fill test_vector with counts for the words that appear in the
            #  vocabulary
            for word in text.split():
                if word in self.vocabulary:
                    index = self.vocabulary[word]
                    test_vector[index] += 1

            # TODO Compute predictions p(y|text)
            preds = np.log(self.priors) + (test_vector * np.log(self.likelihoods)).sum(axis=1)
            # TODO Then get your predictions, yhat
            yhat = np.argmax(preds)
            class_predictions.append(yhat)
        return class_predictions