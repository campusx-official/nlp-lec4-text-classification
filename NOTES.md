# Master Notes: Text Classification (IMDB Sentiment)

These notes cover `text-classification.ipynb` and `word2vec.ipynb`. The code uses current library APIs (pandas 3, scikit-learn 1.x, gensim 4.x, NLTK 3.9+, spaCy 3). Each section marks what the notebooks used that is old, deprecated or wrong.

---

## 0. The big picture

```
raw text → clean → turn text into numbers (vectorize) → split → train classifier → evaluate
```

A model can only work with numbers. The whole lecture is about **different ways of turning a review into a vector**:

| Method | One review becomes | Length of vector |
|---|---|---|
| Bag of Words (CountVectorizer) | word counts | vocabulary size (~48k) |
| TF-IDF | weighted word counts | vocabulary size |
| Word2Vec (average) | mean of word vectors | 100 (own model) / 300 (Google) |
| spaCy `doc.vector` | mean of token vectors | 96 (sm) / 300 (md, lg) |

### Results from the notebooks (10k reviews, 80/20 split)

| Features | Model | Accuracy |
|---|---|---|
| BoW, full vocab | GaussianNB | 63.2% |
| BoW, full vocab | RandomForest | **85.3%** |
| BoW, `max_features=3000` | RandomForest | 83.7% |
| BoW, `ngram_range=(1,2)`, 5000 | RandomForest | 84.1% |
| TF-IDF | RandomForest | 84.8% |
| Own Word2Vec, averaged | RandomForest | 76.8% |
| spaCy `en_core_web_sm` | GaussianNB | 61.2% |

What the results show:
- **GaussianNB is the wrong Naive Bayes for counts**: it assumes each feature follows a bell curve. Use `MultinomialNB` for BoW/TF-IDF (it is built for counts, typically does far better than GaussianNB on text, and trains in under a second). This wasn't re-run on this data.
- Simple BoW/TF-IDF beat averaged embeddings here. **Averaging throws away word order and dilutes strong words** ("terrible" gets averaged with 100 neutral words).

---

## 1. Loading data (pandas)

```python
import numpy as np
import pandas as pd

df = pd.read_csv('IMDB Dataset.csv').iloc[:10_000].copy()

df['sentiment'].value_counts()   # class balance: ~50/50, so accuracy is a fair metric
df.isnull().sum()                # missing values per column
df.duplicated().sum()            # number of fully duplicated rows
df = df.drop_duplicates()
```

**`SettingWithCopyWarning`** (shows up all over the notebooks)
- Cause: `df = temp_df.iloc[:10000]` is a *slice* of another DataFrame. Modifying it made pandas unsure whether you meant to change the original too.
- **pandas 3**: Copy-on-Write is now the default. Every slice behaves like an independent copy and the warning no longer exists.
- On older pandas, add `.copy()` after slicing.
- Prefer `df = df.drop_duplicates()` over `inplace=True`. `inplace` gives no speed benefit and is discouraged.

**`df.iloc[:, 0:1]` vs `df['review']`**
- `df.iloc[:, 0:1]` → a **DataFrame** with one column, shape `(n, 1)`.
- `df['review']` → a **Series**, shape `(n,)`. Vectorizers want a Series (a 1-D list of strings).

---

## 2. Text preprocessing

### Remove HTML tags, lowercase

```python
df['review'] = (df['review']
                .str.replace(r'<.*?>', ' ', regex=True)   # remove <br /> etc.
                .str.lower())
```

- `<.*?>`: `<`, then any characters, **as few as possible** (`?` makes it non-greedy), then `>`. Without `?`, `.*` would swallow everything from the first `<` to the last `>`.
- Replace with a space, not `''`, so `"good.<br />The"` doesn't become `"good.The"`.
- Old way in the notebook: `re.sub(re.compile('<.*?>'), '', x)` through `.apply`. It works, but `.str` methods are vectorized and simpler.

### Remove stopwords

```python
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

sw = set(stopwords.words('english'))      # set, not list

df['review'] = df['review'].apply(
    lambda x: ' '.join(w for w in x.split() if w not in sw)
)
```

How the notebook's version runs, step by step:

```python
df['review'].apply(lambda x: [item for item in x.split() if item not in sw_list]) \
            .apply(lambda x: " ".join(x))
```

1. `.apply(f)` calls `f` on **each cell**. `x` is one review string.
2. `x.split()` splits on whitespace: `"this movie was not good."` → `['this','movie','was','not','good.']`
3. The list comprehension keeps words that are not stopwords: `['movie','good.']`
4. The 2nd `.apply` joins the list back into a string: `"movie good."`
5. The result is assigned back to the column.

Pitfalls:
- **Case-sensitive**: `'This'` ≠ `'this'`, so lowercase first.
- **Punctuation sticks to words**: `'good.'` ≠ `'good'`, so `split()` doesn't separate them.
- **A list makes `in` slow** because it checks items one by one. A set lookup is instant.
- **Removing `not`, `no` and `n't` words flips sentiment**: "not good" becomes "good". For sentiment, consider keeping them:
  `sw -= {'not', 'no', 'nor', "don't", "isn't", "wasn't", "didn't", ...}`
- Two `.apply` calls aren't needed; a single generator inside `' '.join(...)` does it.

---

## 3. Labels and train/test split

```python
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

y = LabelEncoder().fit_transform(df['sentiment'])   # negative → 0, positive → 1 (alphabetical)

X_train, X_test, y_train, y_test = train_test_split(
    df['review'], y, test_size=0.2, random_state=1, stratify=y)
```

- `LabelEncoder` is meant for the **target** `y`. (For input features use `OneHotEncoder`/`OrdinalEncoder`.)
- `random_state` makes the split reproducible. `stratify=y` keeps the same positive/negative ratio in both parts.

### Golden rule: no data leakage

**Fit anything that learns from data (a vocabulary, IDF weights, a Word2Vec model, a scaler) on the training set only.** Then only `transform` the test set.

```python
cv.fit_transform(X_train)   # learn vocabulary from train + convert
cv.transform(X_test)        # use the SAME vocabulary, learn nothing
```

- The text-classification notebook does this correctly for BoW/TF-IDF.
- **The word2vec notebook trains Word2Vec on all 9983 reviews before splitting**, so the test reviews influenced the features. Train Word2Vec on `X_train` only (see section 6).
- Stateless cleaning (lowercasing, removing tags/stopwords) is safe to do before the split, because it learns nothing from the data.

---

## 4. Bag of Words: `CountVectorizer`

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer()                       # max_features=..., ngram_range=(1, 2)
X_train_bow = cv.fit_transform(X_train)      # sparse matrix (7986, 48282)
X_test_bow  = cv.transform(X_test)
cv.get_feature_names_out()                   # the vocabulary
```

- Each column is a vocabulary word, each row is a review, and each value is **how many times the word appears** in that review.
- The default tokenizer already lowercases and strips punctuation, using the token pattern `\b\w\w+\b`, so words of 2+ characters.
- **`max_features=3000`** keeps only the 3000 most frequent words. That gives a smaller and faster matrix, with slightly lower accuracy here (85.3 → 83.7).
- **`ngram_range=(1, 2)`** uses single words **and** word pairs. `"not good"` becomes one feature, which recovers some word order.
- Other useful options: `min_df=5` (ignore very rare words), `max_df=0.9` (ignore words in >90% of docs), `stop_words='english'`.

**Avoid `.toarray()`** (the notebook used it)
- `fit_transform` returns a **sparse** matrix that stores only the non-zero values. Most of the 48k columns are 0 for any review.
- `.toarray()` makes it dense: 7986 × 48282 numbers ≈ 3 GB at int64. Slow, and it can crash on large data.
- RandomForest, MultinomialNB, LogisticRegression and LinearSVC all accept sparse input directly. Only `GaussianNB` needs dense, which is one more reason not to use it for text.

---

## 5. TF-IDF: `TfidfVectorizer`

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()                     # same options as CountVectorizer
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
```

- **TF** (term frequency): how often the word appears in *this* review.
- **IDF** (inverse document frequency): how rare the word is across *all* reviews.
  scikit-learn's formula: `idf = ln((1 + N) / (1 + df)) + 1`
- **TF-IDF = TF × IDF**, and then each row is L2-normalised to length 1, so long reviews don't dominate.
- The effect: words that appear in every review ("movie", "film") get pushed down, and distinctive words ("masterpiece", "waste") get pushed up.
- The IDF values are learned during `fit`, so fit on train only.
- Notebook inconsistency: train used `.toarray()` but test didn't. It still worked because RF accepts both, but keep both sparse.

### Modern way: a `Pipeline`

```python
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB

clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB())
clf.fit(X_train, y_train)          # raw text in
clf.score(X_test, y_test)          # accuracy
clf.predict(["what a fantastic film"])
```

The pipeline fits the vectorizer and the model together, makes leakage impossible, and works with `cross_val_score`/`GridSearchCV`.

---

## 6. Word2Vec (gensim 4.x)

### Idea

- Each word becomes a **dense vector** (e.g. 100 numbers) learned from its **neighbours**.
- Words used in similar contexts get similar vectors: `movie ≈ film`, `great ≈ excellent`.
- **CBOW** (default, `sg=0`) predicts the middle word from its context. **Skip-gram** (`sg=1`) predicts the context from the middle word; it's slower but better for rare words.

### Step 1: Build the corpus (a list of sentences, each a list of words)

```python
import nltk
nltk.download('punkt_tab')         # NLTK ≥ 3.9 uses 'punkt_tab' (the old 'punkt' is gone)
from nltk import sent_tokenize
from gensim.utils import simple_preprocess

story = []
for doc in X_train:                        # train only, to avoid leakage
    for sent in sent_tokenize(doc):        # review → list of sentence strings
        story.append(simple_preprocess(sent))   # sentence → list of clean tokens
```

How one review flows through the loop:

```
"I loved this movie. The acting was great!"
  sent_tokenize      → ['I loved this movie.', 'The acting was great!']
  simple_preprocess  → ['loved','this','movie']   and   ['the','acting','was','great']
story = [['loved','this','movie'], ['the','acting','was','great'], ...]
```

- `sent_tokenize` uses a trained model (Punkt), so `"Mr. Smith"` and `"3.5"` don't break a sentence.
- `simple_preprocess`: lowercases, keeps only alphabetic tokens (drops punctuation and numbers), and **drops tokens shorter than 2 or longer than 15 characters** (`'i'` disappears).
- Splitting by sentence stops the end of one sentence from being used as context for the start of the next.
- `story` has one entry **per sentence**, not per review. Review boundaries disappear.

### Step 2: Create, build vocabulary, train

```python
from gensim.models import Word2Vec

model = Word2Vec(vector_size=100, window=10, min_count=2, workers=4, seed=1)
model.build_vocab(story)
model.train(story, total_examples=model.corpus_count, epochs=model.epochs)
# shortcut that does all three steps:  Word2Vec(sentences=story, vector_size=100, window=10, min_count=2)
```

**Parameters**

| Parameter | Meaning |
|---|---|
| `vector_size=100` | numbers per word (gensim 3 called it `size`) |
| `window=10` | up to 10 words **on each side** count as context (gensim picks a random size between 1 and 10 per word, so nearby words weigh more). Large window → topic similarity, small window → grammatical similarity. |
| `min_count=2` | a word must **appear at least 2 times in the corpus**, or it's ignored. (This is about frequency, not word length.) |
| `sg` | 0 = CBOW (default), 1 = skip-gram |
| `epochs=5` | full passes over the data (gensim 3 called it `iter`) |
| `sample=1e-3` | randomly skips very frequent words ("the") during training |
| `workers` | CPU threads |

**`build_vocab(story)`**: one pass over the data, with no learning yet:
1. Counts every word.
2. Drops words with count < `min_count`.
3. Builds the lookup tables `wv.index_to_key` (list of words, most frequent first) and `wv.key_to_index` (word → row number).
4. Gives every word a **random** starting vector.
5. Stores `model.corpus_count` = the number of sentences.

**`train(...)`**: the actual learning. For each word, it predicts it from its context, measures the error and nudges the vectors. This is repeated `epochs` times.
- `total_examples=model.corpus_count`: the number of sentences, so gensim can lower the learning rate on schedule (0.025 → 0.0001) and report progress.
- `epochs=model.epochs`: the number of passes (5). `train()` requires it explicitly.
- It returns **`(effective_words, raw_words)`**, e.g. `(5875535, 6212140)`:
  - raw = every word read over all epochs (~1.24M words × 5)
  - effective = words actually trained on (lower, because of `min_count` and `sample`)

**Using the trained vectors**

```python
len(model.wv)                         # vocabulary size (31,845 in the notebook)
model.wv['movie']                     # one word → array of 100 numbers
model.wv[['movie', 'great']]          # list of words → shape (2, 100)
'movie' in model.wv                   # vocabulary check (fast)
model.wv.most_similar('great')        # nearest words
model.wv.similarity('good', 'bad')    # cosine similarity
model.save('w2v.model'); Word2Vec.load('w2v.model')
```

The vectors are **computed during `train()`**. After that, `model.wv` works like a lookup dictionary from word to its stored vector.

**gensim 3 → 4 renames**

| Old (gensim 3) | New (gensim 4) |
|---|---|
| `size=` | `vector_size=` |
| `iter=` | `epochs=` |
| `model.wv.vocab` | `model.wv.key_to_index` |
| `model.wv.index2word` | `model.wv.index_to_key` |
| `model['word']` | `model.wv['word']` |

### Step 3: One vector per review (average of word vectors)

The notebook's version:

```python
def document_vector(doc):
    doc = [word for word in doc.split() if word in model.wv.index_to_key]
    return np.mean(model.wv[doc], axis=0)
```

1. Split into words and keep only words that have a vector (unknown words would raise a `KeyError`). After this line `doc` is still **just words**.
2. `model.wv[doc]` **looks up** each word's vector and stacks them as rows, giving shape `(n_words, 100)`.
3. `np.mean(..., axis=0)` averages **down each column**, giving shape `(100,)`, one vector for the whole review.

```
         d0    d1  ... d99
movie  [ 0.5,  0.1, ..., -0.4]
was    [ 0.0, -0.2, ...,  0.1]
great  [ 0.6,  0.4, ...,  0.3]
mean → [0.37, 0.10, ...,  0.0]
```

Three problems in the notebook's version:
1. **Slow (this is why it took 14 minutes):** `index_to_key` is a **list** of 31,845 words, so every `in` check scans it. Use `in model.wv` or `key_to_index`, which are dict lookups. That takes the time from minutes to seconds.
2. **Tokenization mismatch:** the model was trained on `simple_preprocess` tokens, but the function uses `doc.split()`, so `'good.'` and `'Movie'` get silently dropped. Use the same tokenizer for both.
3. **Empty reviews:** if no word is known, `np.mean([])` returns `NaN` and the classifier fails later.

Modern version:

```python
def document_vector(doc):
    words = simple_preprocess(doc)
    if not any(w in model.wv for w in words):
        return np.zeros(model.vector_size)
    return model.wv.get_mean_vector(words, pre_normalize=False)   # skips unknown words itself

X_train_vec = np.array([document_vector(d) for d in tqdm(X_train)])
X_test_vec  = np.array([document_vector(d) for d in tqdm(X_test)])
```

`get_mean_vector` (gensim ≥ 4.2) ignores missing words. Keep `pre_normalize=False` to match `np.mean`; the default `True` first scales each word vector to length 1.

### Pretrained Word2Vec (Google News, 300-d)

```python
import gensim.downloader as api
wv = api.load('word2vec-google-news-300')        # downloads once, then caches; returns KeyedVectors
# or, from a local file:
# from gensim.models import KeyedVectors
# wv = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True, limit=500_000)
wv['cricket'].shape   # (300,)
```

- `KeyedVectors` holds only the vectors, with no training state. You can't continue training it.
- `limit=500_000` loads only the 500k most frequent words, which saves a lot of RAM (the full file has 3M words, ~3.6 GB).
- Google's vectors are case-sensitive and trained on news. Your own model fits movie-review language better, but has less data behind it.

---

## 7. spaCy document vectors

```python
# install once:  python -m spacy download en_core_web_md
import spacy
nlp = spacy.load('en_core_web_md')        # md/lg have real 300-d word vectors

vecs = np.array([doc.vector for doc in nlp.pipe(X_train, batch_size=256,
                                                 disable=['parser', 'ner'])])
```

- `doc.vector` = the **average of its token vectors**, the same averaging idea as section 6.
- **`en_core_web_sm` has no word vectors.** Its `doc.vector` falls back to 96-d context features (that's why the notebook got shape `(7986, 96)`), which are poor for similarity and classification. Use `_md` or `_lg`.
- Old or broken patterns in the notebook:
  - `import en_core_web_sm; en_core_web_sm.load()` → use `spacy.load('en_core_web_sm')`.
  - `pip install .../en_core_web_sm-2.2.5.tar.gz` (spaCy 2 URL, returns 404) → use `python -m spacy download <model>`.
  - A cell used `nlp` before the install cell ran, so the notebook was run out of order.
- **`nlp.pipe(...)`** processes texts in batches, which is much faster than calling `nlp(text)` in a loop. Disabling components you don't need (`parser`, `ner`) speeds it up further.

---

## 8. tqdm: progress bars

```python
from tqdm import tqdm          # in Jupyter: from tqdm.auto import tqdm
for doc in tqdm(texts): ...
```

`tqdm` wraps any iterable and shows a progress bar. **It doesn't change the loop's result.**

```
100%|██████| 9983/9983 [14:20<00:00, 11.59it/s]
 done   done/total  elapsed<remaining  speed
```

For pandas: `tqdm.pandas()` and then `df['col'].progress_apply(f)`.

---

## 9. Classifiers and evaluation

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=1)
rf.fit(X_train_bow, y_train)
y_pred = rf.predict(X_test_bow)

accuracy_score(y_test, y_pred)
confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred))     # precision, recall, F1 per class
```

**Which Naive Bayes?**

| Model | Assumes features are | Use for |
|---|---|---|
| `MultinomialNB` | counts / frequencies | BoW, TF-IDF (best fit for text) |
| `BernoulliNB` | 0/1 presence | binary BoW |
| `GaussianNB` | continuous, bell-shaped | dense embeddings (Word2Vec/spaCy), **not** counts |

**Confusion matrix** (rows = actual, columns = predicted, class order 0 = negative, 1 = positive):

```
               pred neg  pred pos
actual neg   [[  TN        FP  ]
actual pos    [  FN        TP  ]]
```

Notebook example `[[717, 235], [499, 546]]`: GaussianNB misclassified 499 positive reviews as negative.

**Other good text classifiers:** `LogisticRegression(max_iter=1000)` and `LinearSVC` work very well with sparse TF-IDF and are fast. RandomForest is slow on very wide sparse matrices.

Set `random_state` on RandomForest too. Without it, accuracy changes slightly on every run.

---

## 10. Checklist

1. Clean text: remove HTML, lowercase, handle punctuation. Be careful removing negation stopwords.
2. Split **before** fitting anything that learns (vectorizer, Word2Vec). Use `stratify=y`.
3. BoW/TF-IDF: keep them sparse, try `ngram_range=(1, 2)` and `min_df`, use MultinomialNB, LogisticRegression or LinearSVC.
4. Embeddings: use the same tokenizer for training and lookup, use dict/`in model.wv` lookups, handle empty docs, use `nlp.pipe` for spaCy.
5. Wrap vectorizer and model in a `Pipeline`.
6. Report the confusion matrix and the classification report, not just accuracy.
