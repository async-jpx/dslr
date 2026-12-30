# dslr

A Hogwarts Sorting Hat: it reads students' course scores and predicts their house, using logistic regression written by hand. This is the mandatory part of the 42/1337 project *Data Science × Logistic Regression* (subject version 5).

```mermaid
flowchart LR
    A[dataset_train.csv<br>1600 students, houses known] --> B[describe.py<br>numbers]
    A --> C[histogram, scatter_plot, pair_plot<br>charts]
    C -->|choose 10 courses| D[logreg_train.py<br>gradient descent]
    A --> D
    D --> E[weights.json]
    E --> F[logreg_predict.py]
    G[dataset_test.csv<br>400 students, houses unknown] --> F
    F --> H[houses.csv]
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 describe.py datasets/dataset_train.csv
python3 histogram.py datasets/dataset_train.csv
python3 scatter_plot.py datasets/dataset_train.csv
python3 pair_plot.py datasets/dataset_train.csv
python3 logreg_train.py datasets/dataset_train.csv
python3 logreg_predict.py datasets/dataset_test.csv weights.json
```

Each chart opens in a window and is also saved in `charts/`.

## What the charts answer

**Which course has a homogeneous score distribution between the four houses?** Care of Magical Creatures. The four houses have almost the same average and the same spread. Arithmancy is a close second: its averages also match, but Ravenclaw's scores are more spread out.

![Histograms of the 13 courses](charts/histogram.png)

**What are the two features that are similar?** Astronomy and Defense Against the Dark Arts. Their correlation is -1: a Defense score is always the Astronomy score divided by -100.

![Astronomy against Defense Against the Dark Arts](charts/scatter_plot.png)

**Which features go in the logistic regression?** Ten of the thirteen. Arithmancy and Care of Magical Creatures are left out because the houses overlap in them. Defense Against the Dark Arts is left out because it repeats Astronomy.

![Pair plot](charts/pair_plot.png)

## How the Sorting Hat decides

```mermaid
flowchart LR
    S[10 scores of a student] --> N[standardise<br>score - mean, / std]
    N --> G[Gryffindor model] --> M{highest<br>probability}
    N --> H[Hufflepuff model] --> M
    N --> R[Ravenclaw model] --> M
    N --> L[Slytherin model] --> M
    M --> O[house]
```

Each model answers one yes/no question, "is this student in my house?". That is one-vs-all.

| Step | Formula | Function in `toolkit/logreg.py` |
|---|---|---|
| Score to probability | `h = 1 / (1 + e^-(X·theta))` | `sigmoid` |
| How wrong the model is | `J = -1/m · sum(y·log(h) + (1-y)·log(1-h))` | `cost` |
| Which way is downhill | `dJ/dtheta_j = 1/m · sum((h - y)·x_j)` | `gradient` |
| Take a step, 2000 times | `theta = theta - learning_rate · gradient` | `gradient_descent` |

A missing score is replaced by the course average.

## How accurate it is

The subject asks for at least 98% on `dataset_test.csv`, whose answers are not given. So accuracy is measured on training students hidden from the model (10-fold cross-validation, 5 shuffles):

```bash
python3 tests/measure_accuracy.py     # 98.19%
```

That is only just above 98%, so on 400 students the result can land on either side of the line. 29 of the 1600 training students have scores that look like another house's, and other kinds of model get the same 29 wrong, so more tuning is unlikely to help.

## Files

| File | Role |
|---|---|
| `describe.py`, `histogram.py`, `scatter_plot.py`, `pair_plot.py`, `logreg_train.py`, `logreg_predict.py` | the six programs of the subject |
| `toolkit/data.py` | reads the CSV files |
| `toolkit/stats.py` | count, mean, std, min, max, percentile, correlation, as plain loops |
| `toolkit/logreg.py` | the logistic regression |
| `toolkit/charts.py` | colours and saving of the charts |
| `tests/` | automatic checks: `pip install -r requirements-dev.txt && python3 -m pytest` |

NumPy is used only for matrix multiplication and `exp`/`log`, and Matplotlib only for drawing. pandas appears only in the tests, to verify the statistics.
