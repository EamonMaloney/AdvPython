import argparse
import string
import xml.etree.ElementTree as ET
from collections import Counter

import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

stemmer = PorterStemmer()

def parse_xml(path):
    """
    Return a list of docid, text pairs from <doc><docid/><msgtext/></doc>
    Docs missing a field are skipped
    """
    root = ET.parse(path).getroot()
    docs = []
    for doc in root.iter("doc"):
        docid = doc.findtext("docid")
        text = doc.findtext("msgtext")
        if docid is None or text is None:
            continue
        docs.append((docid.strip(), text))
    return docs

class Tokenizer:
    """
    Turns a string into a list of string tokens.
    """
    def tokenize(self, text):
        raise NotImplementedError("Tokenizers must implement this method")

class WhitespaceTokenizer(Tokenizer):
    def tokenize(self, text):
        return text.split()

class NLTKTokenizer(Tokenizer):
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download("punkt_tab", quiet=True)
            nltk.download('punkt')
    def tokenize(self, text):
        return word_tokenize(text)

class CharNGramTokenizer(Tokenizer):
    def __init__(self, n=4):
        self.n = n

    def tokenize(self, text):
        grams = []
        for i in range(len(text) - self.n + 1):
            grams.append(text[i:i + self.n])
        return grams

TOKENIZERS = {
    "whitespace": WhitespaceTokenizer,
    "nltk": NLTKTokenizer,
    "ngram": CharNGramTokenizer,
}

def process(text, tokenizer, stem):
    cleaned = []
    for token in tokenizer.tokenize(text):
        token = token.lower()
        token = token.strip(string.punctuation)
        if token == "":
            continue
        if stem:
            token = stemmer.stem(token)
        cleaned.append(token)
    return cleaned

def build_index(docs, tokenizer, stem):
    index = {}
    for docid, text in docs:
        term_frequency = Counter(process(text, tokenizer, stem))
        for token, tf in term_frequency.items():
            index.setdefault(token, []).append((docid, tf))
    return index

def search(index, query, tokenizer, stem):
    terms = []
    for word in query.split():
        terms.extend(process(word, tokenizer, stem))
    if not terms:
        return []
    doc_sets = [{d for d, _ in index.get(t,[])} for t in terms]
    return sorted(set.intersection(*doc_sets), key=lambda d: (len(d), d))

def main():
    parser = argparse.ArgumentParser(description="Build an inverted index")
    parser.add_argument("-f", "--file", required=True, help="path to the XML collection")
    parser.add_argument("-t", "--tokenizer", choices=sorted(TOKENIZERS), required=True)
    parser.add_argument("-s", "--stem", action="store_true", help="apply the Porter stemmer")
    args = parser.parse_args()

    docs = parse_xml(args.file)
    tokenizer = TOKENIZERS[args.tokenizer]()
    index = build_index(docs, tokenizer, args.stem)
    print(len(docs), "documents,", len(index), "index terms")

    for query in ["system", "compatibility", "system compatibility"]:
        print(query, search(index, query, tokenizer, args.stem))

if __name__ == "__main__":
    main()
