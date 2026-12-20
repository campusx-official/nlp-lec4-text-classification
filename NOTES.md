# NLP Notes: Text Classification

## 1. Text preprocessing

```python
df['review'] = df['review'].str.replace(r'<.*?>', ' ', regex=True).str.lower()

from nltk.corpus import stopwords            # nltk.download('stopwords') once
sw = set(stopwords.words('english'))         # set = fast lookup
df['review'] = df['review'].apply(lambda x: ' '.join(w for w in x.split() if w not in sw))
```

- `<.*?>` removes HTML tags. The `?` makes it non-greedy, so it stops at the first `>`.
- `x.split()` splits on whitespace, so punctuation stays attached (`'good.'` ≠ `'good'`).
- Stopword matching is case-sensitive, so lowercase first.
- For sentiment, think twice about removing `not` and `no`: "not good" becomes "good".

## 2. Bag of Words

```python
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(ngram_range=(1, 2), max_features=5000)
X_train_bow = cv.fit_transform(X_train)   # learn vocabulary from train only
X_test_bow  = cv.transform(X_test)        # reuse it on test
```

- Each row is a review, each column is a vocabulary word, and each value is the word's count.
- `ngram_range=(1, 2)` adds word pairs (e.g. "not good"), which keeps a little word order.
- `max_features` keeps only the N most frequent words.
- Keep the matrix sparse. `.toarray()` makes it huge.
- Fit the vectorizer on train only, otherwise the test data leaks in.

## 3. TF-IDF

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
```

- **TF**: how often the word appears in this review.
- **IDF**: how rare the word is across all reviews. scikit-learn computes `ln((1+N)/(1+df)) + 1`.
- Common words ("movie") get pushed down, and distinctive words ("masterpiece") get pushed up.
- For BoW/TF-IDF features, use `MultinomialNB`, not `GaussianNB`.

## 4. Word2Vec (gensim 4)

**Idea:** each word becomes a dense vector learned from its neighbouring words, so similar words get similar vectors (`movie ≈ film`).
- **CBOW** (`sg=0`, the default) predicts a word from its context.
- **Skip-gram** (`sg=1`) predicts the context from the word.

**Corpus: a list of sentences, each a list of words**

```python
from nltk import sent_tokenize               # nltk.download('punkt_tab')
from gensim.utils import simple_preprocess

story = [simple_preprocess(s) for doc in X_train for s in sent_tokenize(doc)]
# "I loved this movie. Great acting!" → [['loved','this','movie'], ['great','acting']]
```

- `sent_tokenize` turns a review into a list of sentence strings.
- `simple_preprocess` lowercases, removes punctuation and numbers, and drops tokens under 2 or over 15 characters.
- Splitting by sentence stops one sentence from being used as context for the next.

**Train**

```python
from gensim.models import Word2Vec
model = Word2Vec(vector_size=100, window=10, min_count=2)
model.build_vocab(story)
model.train(story, total_examples=model.corpus_count, epochs=model.epochs)
```

| Setting | Meaning |
|---|---|
| `vector_size=100` | numbers per word |
| `window=10` | up to 10 words on each side count as context |
| `min_count=2` | ignore words that appear fewer than 2 times in the corpus |
| `epochs=5` | passes over the data (default) |

- **`build_vocab`**: counts words, drops rare ones, builds the vocabulary (`wv.index_to_key`, `wv.key_to_index`), gives each word a random vector, and stores the number of sentences in `corpus_count`.
- **`train`**: learns the vectors.
  - `total_examples` is the number of sentences, which gensim needs to lower the learning rate on schedule.
  - It returns `(words trained on, words read)`. The first is smaller because rare and very frequent words get skipped.
- After training, `model.wv` is a lookup table: `model.wv['movie']` gives that word's 100 numbers.
- Useful calls: `model.wv.most_similar('great')` and `model.wv.similarity('good', 'bad')`.
- Old gensim 3 names: `size` → `vector_size`, `iter` → `epochs`, `wv.vocab` → `wv.key_to_index`, `index2word` → `index_to_key`.

## 5. One vector per review: average the word vectors

```python
def document_vector(doc):
    words = [w for w in simple_preprocess(doc) if w in model.wv]   # same tokenizer as training
    return np.mean(model.wv[words], axis=0) if words else np.zeros(model.vector_size)
```

- `model.wv[words]` looks up the stored vectors, one row per word, giving shape `(n_words, 100)`.
- `mean(axis=0)` averages each column, giving one `(100,)` vector for the review.
- Use `w in model.wv` (a dictionary lookup), not `w in model.wv.index_to_key` (a list scan). The list version is why the original loop took 14 minutes.
- Averaging loses word order and dilutes strong words. That's why it scored lower (76.8%) than TF-IDF (84.8%) here.

## 6. Pretrained vectors

```python
import gensim.downloader as api
wv = api.load('word2vec-google-news-300')   # 300-d vectors, trained on Google News

import spacy                                 # python -m spacy download en_core_web_md
nlp = spacy.load('en_core_web_md')
vecs = [d.vector for d in nlp.pipe(texts)]   # doc.vector = average of its token vectors
```

- `en_core_web_sm` has no real word vectors, which is why it gave 96-d vectors and a poor score. Use `_md` or `_lg`.
