"""logreg_train.py - train the Sorting Hat and save its weights.

Usage: python3 logreg_train.py datasets/dataset_train.csv
Creates: weights.json
"""

import json
import sys

from toolkit import logreg
from toolkit.data import DataError, feature_columns, houses_of, read_csv

# Chosen from the pair plot: 10 of the 13 courses.
# Left out: Arithmancy and Care of Magical Creatures (the four houses overlap,
# so they say nothing about the house) and Defense Against the Dark Arts (it is
# exactly Astronomy / -100, so it repeats what Astronomy already says).
FEATURES = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
]
WEIGHTS_FILE = "weights.json"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 logreg_train.py dataset_train.csv")
    try:
        table = read_csv(sys.argv[1])
        houses = houses_of(table)
        columns = feature_columns(table, FEATURES)
        model, costs = logreg.train(columns, houses, FEATURES)
        with open(WEIGHTS_FILE, "w", encoding="utf-8") as file:
            json.dump(model, file, indent=2)
    except (DataError, OSError) as error:
        sys.exit(f"Error: {error}")

    print(f"Trained on {len(houses)} students and {len(FEATURES)} courses.")
    print("Final cost of each model (it starts at 0.693, a coin flip):")
    for house, value in costs.items():
        print(f"  {house:<11} {value:.4f}")

    answers = logreg.predict(columns, model)
    right = sum(answer == house for answer, house in zip(answers, houses))
    print(f"Right on the students it trained on: {right}/{len(houses)} "
          f"({100 * right / len(houses):.2f}%)")
    print(f"Weights saved to {WEIGHTS_FILE}")


if __name__ == "__main__":
    main()
