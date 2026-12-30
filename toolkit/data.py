"""Read the Hogwarts CSV files.

A table is a plain dictionary: {column name: list of cells, one per student}.
In a numeric column, a missing score is stored as None.
"""

import csv
import math

HOUSE_COLUMN = "Hogwarts House"
HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]


class DataError(Exception):
    """The file cannot be used. The message is shown to the user."""


def read_csv(path):
    """Return the file as {column name: list of text cells}."""
    try:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise DataError(f"cannot read {path}: {error}")

    rows = [row for row in rows if row]  # ignore blank lines
    if len(rows) < 2:
        raise DataError(f"{path} has no data")
    header, students = rows[0], rows[1:]
    for number, row in enumerate(students, start=1):
        if len(row) != len(header):
            raise DataError(f"{path}: student row {number} has {len(row)} cells, "
                            f"but there are {len(header)} columns")
    return {name: [row[i].strip() for row in students]
            for i, name in enumerate(header)}


def to_number(cell):
    """'12.5' -> 12.5, and '' -> None (missing). Any other text is an error."""
    if cell == "":
        return None
    number = float(cell)
    return number if math.isfinite(number) else None


def numeric_columns(table):
    """Keep only the columns that hold numbers, and convert their cells."""
    numeric = {}
    for name, cells in table.items():
        try:
            numbers = [to_number(cell) for cell in cells]
        except ValueError:
            continue  # at least one cell is real text, like a first name
        if any(number is not None for number in numbers):
            numeric[name] = numbers
    return numeric


def courses(table):
    """The numeric columns that are Hogwarts courses (Index is a row number)."""
    numeric = numeric_columns(table)
    numeric.pop("Index", None)
    if not numeric:
        raise DataError("no course with numeric scores was found")
    return numeric


def feature_columns(table, features):
    """The chosen courses as numbers, ready for training or prediction."""
    columns = {}
    for name in features:
        if name not in table:
            raise DataError(f"the column '{name}' is missing")
        try:
            columns[name] = [to_number(cell) for cell in table[name]]
        except ValueError as error:
            raise DataError(f"the column '{name}' holds text: {error}")
    return columns


def houses_of(table):
    """The house of each student. Every student must have one."""
    if HOUSE_COLUMN not in table:
        raise DataError(f"the column '{HOUSE_COLUMN}' is missing")
    houses = table[HOUSE_COLUMN]
    for number, house in enumerate(houses, start=1):
        if house not in HOUSES:
            raise DataError(f"student row {number} has no valid house: '{house}' "
                            "(use dataset_train.csv, not dataset_test.csv)")
    return houses


def known(values):
    """Drop the missing scores."""
    return [value for value in values if value is not None]


def scores_by_house(scores, houses):
    """Split one course into {house: known scores of its students}."""
    groups = {house: [] for house in HOUSES}
    for score, house in zip(scores, houses):
        if score is not None:
            groups[house].append(score)
    return groups
