"""How good is the Sorting Hat on students it has never seen?

Usage: python3 tests/measure_accuracy.py [datasets/dataset_train.csv]

dataset_test.csv has no answers, so we hide part of the training file:
shuffle the 1600 students, cut them into 10 groups, train on 9 groups, test on
the hidden one, and repeat until each group was hidden once. This is called
10-fold cross-validation. We redo it with 5 different shuffles, because one
lucky shuffle proves nothing.

This is a check, not one of the programs that the subject asks for.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from logreg_train import FEATURES  # noqa: E402
from toolkit import logreg  # noqa: E402
from toolkit.data import feature_columns, houses_of, read_csv  # noqa: E402

FOLDS = 10
SHUFFLES = 5


def pick(columns, houses, rows):
    return ({name: [values[i] for i in rows] for name, values in columns.items()},
            [houses[i] for i in rows])


def cross_validate(columns, houses, features, seed):
    """Return (right answers over all the hidden groups, worst group's accuracy)."""
    order = list(range(len(houses)))
    random.Random(seed).shuffle(order)
    right, worst = 0, 1.0
    for fold in range(FOLDS):
        hidden = order[fold::FOLDS]
        hidden_set = set(hidden)
        rest = [i for i in order if i not in hidden_set]
        model, _ = logreg.train(*pick(columns, houses, rest), features)
        hidden_columns, truth = pick(columns, houses, hidden)
        answers = logreg.predict(hidden_columns, model)
        good = sum(a == t for a, t in zip(answers, truth))
        right += good
        worst = min(worst, good / len(hidden))
    return right, worst


def main():
    path = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    table = read_csv(path)
    houses, columns = houses_of(table), feature_columns(table, FEATURES)
    total = 0
    for seed in range(SHUFFLES):
        right, worst = cross_validate(columns, houses, FEATURES, seed)
        total += right
        print(f"shuffle {seed + 1}: {right}/{len(houses)} = {right / len(houses):.2%}"
              f"  (worst group {worst:.2%})")
    print(f"Average accuracy on unseen students: {total / (SHUFFLES * len(houses)):.2%}")


if __name__ == "__main__":
    main()
