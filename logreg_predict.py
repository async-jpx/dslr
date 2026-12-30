"""logreg_predict.py - send each student to a house.

Usage: python3 logreg_predict.py datasets/dataset_test.csv weights.json
Creates: houses.csv
"""

import csv
import json
import sys

from toolkit import logreg
from toolkit.data import HOUSE_COLUMN, HOUSES, DataError, feature_columns, read_csv

OUTPUT_FILE = "houses.csv"


def load_model(path):
    """Read the file made by logreg_train.py, and check that it is complete."""
    try:
        with open(path, encoding="utf-8") as file:
            model = json.load(file)
        size = len(model["features"]) + 1
        for name in model["features"]:
            float(model["scaling"][name]["mean"])
            float(model["scaling"][name]["std"])
        complete = size > 1 and all(len(model["weights"][house]) == size
                                    for house in HOUSES)
    except OSError as error:
        raise DataError(f"cannot read {path}: {error}")
    except (ValueError, KeyError, TypeError):
        complete = False
    if not complete:
        raise DataError(f"{path} is not a weights file made by logreg_train.py")
    return model


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 logreg_predict.py dataset_test.csv weights.json")
    try:
        table = read_csv(sys.argv[1])
        model = load_model(sys.argv[2])
        columns = feature_columns(table, model["features"])
        answers = logreg.predict(columns, model)
        indexes = table.get("Index", range(len(answers)))
        with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["Index", HOUSE_COLUMN])
            writer.writerows(zip(indexes, answers))
    except (DataError, OSError) as error:
        sys.exit(f"Error: {error}")
    print(f"{len(answers)} students sorted. Answers saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
