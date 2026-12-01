### *Problem 1)*

### Data and Sampling

Each row pairs one of 250 politician names with one of 10,000 index names and a label (1 = same person). Out of 2.5 million pars there are only 861 matches (.03%), so accuracy is not helpful. Always guessing "no match" would be 99.97% accurate. It is better to use precision, recall, and F1 instead.

Instead, split by person. The first 200 query names are train and the last 50 are test, so no one is in both. I sampled 10% as allowed, but a 10% sample would leave only ~17 matches in the test set. To account for this, I kept every match and sampled 10% of the non-matches with a fixed seed (42). This makes precision optimistic, but every method uses the same sample so it is still fair. Thresholds were picked on train and scores are reported after test.

### Results (test set)

| | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Exact Match | — | 1.000 | 0.100 | 0.182 |
| Jaccard Similarity | 0.778 | 0.725 | 0.312 | 0.437 |
| Levenshtein | 0.511 | 0.650 | 0.419 | 0.510 |
| Cosine Similarity | 0.351 | 0.790 | 0.681 | 0.732 |
| BPE + Cosine Similarity (bonus) | 0.484 | 0.875 | 0.613 | 0.721 |

### (B) Exact Match

Exact match never makes a wrong match (precision 1.0) but only finds 10% of the real ones, since most aliases aren't spelled the same. The threshold doesn't matter here because the score is always 0 or 1.

### (C) Jaccard Similarity

I compare the set of letters in each name (lowercased, spaces removed). Shared letters divided by all unique letters. It ignores letter order, so two different names made of similar letters can look alike.

### (D) Changing the Threshold

*What does a threshold of 1.0 mean? What about 0.01?*

A higher threshold needs more similarity to count as a match, so precision goes up and recall goes down. A lower one does the opposite. At 1.0 the names need exactly the same letters, so there are almost no wrong matches but most real ones get missed (high precision, low recall). At 0.01 sharing one letter is enough, so nearly every real match is found but almost everything flagged is wrong (high recall, very low precision).

### (E) Jaccard Threshold

![Jaccard precision/recall vs. threshold](plots/pr-threshold-jaccard.png)

At the default of 0.5, precision was only 0.02 because unrelated names share a lot of common letters. Precision doesn't go up until about 0.6. F1 peaks at **0.778** on train. On test that gives precision 0.725, recall 0.312, and F1 0.437. It beats exact match, but still misses most aliases that are spelled differently. A user who cares more about precision or recall could pick a different point on the curve.

### (F) Levenshtein

![Levenshtein precision/recall vs. threshold](plots/pr-threshold-levenshtein.png)

Levenshtein counts the single-letter edits needed to turn one name into the other. I converted it to a 0–1 score with 1 − distance / length of the longer name.

Using Jaccard's threshold wouldn't make sense since the two methods score on different scales. The best threshold on train was **0.511**. On test that gives precision 0.650, recall 0.419, and F1 0.510. Because it pays attention to letter order it handles typos and small spelling changes better than Jaccard, but it still misses aliases that are completely different names.

### (G) TF-IDF + Cosine Similarity

*(a) Why use character n-grams instead of full names?*

If the full name were the token, two names would only match if they were identical, which is just exact match again. Character n-grams work like subword tokens: they give partial credit ("Jon Smith" and "John Smith" share most of their chunks) and handle typos, spelling variants, and names that weren't seen before. TF-IDF also gives common chunks like "an" or "er" low weight and rare ones high weight, which fixes Jaccard's problem of matching names just because they share common letters.

*(e) Threshold*

![TF-IDF precision/recall vs. threshold](plots/pr-threshold-tfidf.png)

The best threshold on train was **0.351** (train F1 = 0.810). It's lower than the others because unrelated names share almost no rare chunks and score near 0, so even a moderate score is a strong sign of a match.

*(f) Results*

On test: precision 0.790, recall 0.681, F1 0.732, the best of all four methods by a lot. It can connect names that share a distinctive piece like a surname even when the rest is different. It still can't link aliases with nothing in common, like a nickname.

### (K) English–Chinese Names

The same person often shows up twice, once in each language, e.g. "George Washington" and "乔治·华盛顿". The two share no characters, so every method here would score thrm 0. Chinese versions of foreign names are spelled by sound, so I would first convert the Chinese characters to pinyin (e.g. with `pypinyin`) and then compare how the names sound using a phonetic method like Soundex or Metaphone. I'd also convert Traditional characters to Simplified and handle the family-name-first order. A stronger option is a multilingual model like LaBSE that puts names from both languages in the same vector space. Wikidata also already links names in every language to the same person ID, which could be used as training data or as a lookup table.

### (L) Bonus

*(a) Another approach: BPE tokens + TF-IDF cosine*

![BPE TF-IDF precision/recall vs. threshold](plots/pr-threshold-bpe_tfidf.png)

For this I used Byte-Pair Encoding from Jurafsky&Martin. In part G every 1–4 letter chunk was a token, which is a fixed rule. BPE instead learns the tokens from the data. It starts with single letters and keeps merging the most frequent neighboring pair (Fig. 2.6), so common name pieces like "\_ant" + "on" or "\_k" + "ar" become one token. I split names on spaces and marked the start of each word like the book does, so merges never cross words. Following Section 2.4.2, the merges are learned only from the training names (500 merges, 744 token vocabulary) and then applied to the test names in the order they were learned. After that I ran the same TF-IDF + cosine similarity as part G on the BPE tokens.

The best threshold on train was **0.484** (train F1 = 0.784). On test it got precision 0.875, recall 0.613, and F1 0.721. That's the highest precision of any fuzzy method but a little lower recall, so F1 ends up just under the character n-gram version (0.732). This makes sense because BPE splits each name only one way, so two names have fewer overlapping chunks than with every possible n-gram. Matches it does find are more reliable, but it misses some that only share a small piece.

*(b) Multiprocessing*

Machine: Intel Core i7-1280P (14 cores / 20 threads), 31.6 GB RAM, Windows 11 Pro, Python 3.14.7.

I used `multiprocessing.Pool` to split the pairs into chunks of 5,000 and score them across 14 workers (`-w 14`). `pool.imap` returns chunks in order, so the results file is identical. The parallel TF-IDF run on test gave the same precision, recall, and F1 (0.790 / 0.681 / 0.732). Times are for scoring the ~200k training pairs:

| | 1 worker | 14 workers |
|---|---|---|
| Jaccard | 1.6 s | 21.2 s |
| TF-IDF | 28.7 s | 78.7 s |
| BPE + TF-IDF | 16.2 s | 74.2 s |

Overall the parallel version was slower. Looking at the logs, almost all of that time is startup. On Windows each worker starts a new Python process that re-imports sklearn, and for TF-IDF each worker also gets its own copy of ~10,000 name vectors. TF-IDF took 72 s to reach the first 50,000 pairs, then only ~6 s for the other 150,000, which is about 3x faster than the single worker on that same stretch (~19 s). So the scoring itself does speed up, but each pair takes microseconds and there are only 200k of them, so the startup cost never pays off. Multiprocessing would make sense on the full 2.5 million pairs or with a slower scorer, or with fewer workers and a startup that doesn't copy the vectors to every process.