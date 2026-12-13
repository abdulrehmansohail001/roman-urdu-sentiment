# Roman Urdu Sentiment Classifier

CS344 Artificial Intelligence, Fall 2026, Air University Multan.

Classifies a Roman Urdu comment as Positive, Negative or Neutral. Naive Bayes and
Logistic Regression (plain gradient descent and Adam) are written from scratch with
NumPy. The project also tests spelling normalization (a variant dictionary and an
edit distance merge) and other feature ideas.

## Setup (Windows, Python 3.10 or newer)

```powershell
py -m pip install -r requirements.txt
```

## Run

Download the dataset and build the train/test split:

```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00458/Roman%20Urdu%20DataSet.csv" -OutFile data\data.csv
py src\prep.py
```

Run all experiments (writes `results.csv`, takes a few minutes):

```powershell
py src\run_experiments.py
```

Train the final model, make the plots and start the demo:

```powershell
py src\train_final.py
py src\make_plots.py
py src\app.py
```

`py src\demo.py` runs the same demo in the console.

## Files

| File | Purpose |
|---|---|
| `src/prep.py` | load data, fix labels, 80/20 split, majority baseline |
| `src/clean.py` | text cleaning and tokenizer |
| `src/normalize.py` | spelling variant dictionary and edit distance merge |
| `src/features.py` | bag of words, bigram, letter group and negation options |
| `src/naive_bayes.py` | Naive Bayes with Laplace smoothing |
| `src/logreg.py` | softmax Logistic Regression, gradient descent and Adam |
| `src/metrics.py` | confusion matrix, precision, recall, F1 |
| `src/run_experiments.py` | main experiment table |
| `src/run_extra.py`, `run_negation.py`, `run_balanced.py` | extra experiments |
| `src/train_final.py`, `predictor.py` | final model and prediction |
| `src/demo.py`, `app.py` | console and window demo |

## Data

Roman Urdu Data Set, UCI Machine Learning Repository (about 20,000 comments labelled
Positive, Negative or Neutral). Cite: Sharf, Z. and Rahman, S. (2018).

## Declarations

- Libraries: NumPy, Matplotlib. Tkinter (comes with Python) for the window.
- AI tool: code and explanations were written with help from Claude (Anthropic).
  Add what you changed or checked yourself.

## Limitations

The model counts words and ignores word order, so it can miss negation
("acha nhi"). Rare spellings and rare words have weak evidence, and the dataset
labels are noisy. It is a sentiment model, not an abuse detector, and should not be
used alone to remove comments or judge people.
