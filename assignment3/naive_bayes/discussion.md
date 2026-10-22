### *Problem 1)*

    (A) Take a look at my attempt at Naive Bayes. How is it different from yours? What could you have done differently? What do you
    think I could have done better? Provide some comments.
One thing I could have done better in my code is addressing unknown words. My smoothing denominator was total_words_in_class + alpha * len(vocabulary)
while the one in the solution was with alpha * (len(vocabulary) + 1) + word_counts_per_class[auth]. Mine would not be able to account for unknown words. 
The solution's *for token, idx in vocab...* loop re-slices *training_matrix* once per word per class. Mine computes *class_rows.sum(axis=0)* once per class and 
fills each likelihood row in one vectorized line so it scales better with a large vocabulary. 

### Part C Test Outputs
========================================================================= test session starts =========================================================================
platform win32 -- Python 3.14.7, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\eamon\anaconda3\envs\dsan5400\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\eamon\AdvPython Coding\assignment3\naive_bayes
configfile: pytest.ini
plugins: anyio-4.14.2
collected 3 items                                                                                                                                                      

tests/test_naive_bayes.py::test_nb_class_priors PASSED                                                                                                           [ 33%]
tests/test_naive_bayes.py::test_nb_class_likelihoods PASSED                                                                                                      [ 66%]
tests/test_naive_bayes.py::test_nb_class_likelihoods_sum_to_one PASSED                                                                                           [100%]

========================================================================== 3 passed in 1.44s ==========================================================================
(dsan5400) PS C:\Users\eamon\AdvPython Coding\assignment3\naive_bayes> 




### *Problem 2)*

I built three index over the collection (whitespace, NLTK, and 4-grams). Every token was lowercased and stripped of punctuation. There is also an optional PorterStemmer from NLTK. Each lists the docid and term frequency pairs. All queries go through the tokenizing and normalizing process, so searching is case-insensitive. Results are unranked.

### (E) Query: "system"

| Collection | Doc IDs |
|---|---|
| initial | 3, 1127, 2552, 3319, 5653, 8772, 8935, 14398, 16515, 16638 |
| additional | 615, 3598, 6851, 13029, 13591, 14378, 16841 |

All three indexes returned the same documents. Due to the lowercasing, "system" and "System" are the same, and stripping the edge punctuation will also match "system," or other instances. In the 4-gram character index the query would become "syst", "yste" and "stem" and would return only if it had all three. This means the index could hypothetically return extra documents like "systematic."

### (F) Query: "compatibility"

| Collection | Doc IDs |
|---|---|
| initial | 8772, 14398 |
| additional | 3598, 5811 |

Only two documents in both collections contain this word. Because of the 4-gram index being more specific with longer words, it makes accidental matches less likely than for a shorter wrod. 

### (G) Query: "system" and "compatibility"

| Collection | Doc IDs |
|---|---|
| initial | 8772, 14398 |
| additional | 3598 |

Each word is looked up seperately and the two sets of document IDs are intersected. On the initial file both documents from Part F also contain system, so the result is the same. On the additional file, document 5811 contains "compatibility" but not "system," so it drops and only 3598 is there. Both return at least one document. 








