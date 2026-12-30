"""describe.py - statistics of every numeric column of a dataset.

Usage: python3 describe.py datasets/dataset_train.csv
"""

import shutil
import sys

from toolkit import stats
from toolkit.data import DataError, known, numeric_columns, read_csv

ROWS = [
    ("Count", stats.count),
    ("Mean", stats.mean),
    ("Std", stats.std),
    ("Min", stats.minimum),
    ("25%", lambda values: stats.percentile(values, 25)),
    ("50%", lambda values: stats.percentile(values, 50)),
    ("75%", lambda values: stats.percentile(values, 75)),
    ("Max", stats.maximum),
]


def describe(columns):
    """Return {column name: list of the 8 statistics, in the order of ROWS}."""
    result = {}
    for name, values in columns.items():
        values = known(values)
        result[name] = [compute(values) for _, compute in ROWS]
    return result


def print_table(result, screen_width):
    """Print the columns side by side, in blocks that fit the screen."""
    blocks, block, used = [], [], 6
    for name, numbers in result.items():
        cells = [name] + [f"{number:.6f}" for number in numbers]
        width = stats.maximum([len(cell) for cell in cells]) + 2
        if block and used + width > screen_width:
            blocks.append(block)
            block, used = [], 6
        block.append((cells, width))
        used += width
    blocks.append(block)

    labels = [""] + [label for label, _ in ROWS]
    for number, block in enumerate(blocks):
        if number > 0:
            print()
        for line, label in enumerate(labels):
            print(f"{label:<6}" + "".join(f"{cells[line]:>{width}}"
                                          for cells, width in block))


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 describe.py dataset.csv")
    try:
        columns = numeric_columns(read_csv(sys.argv[1]))
    except DataError as error:
        sys.exit(f"Error: {error}")
    if not columns:
        sys.exit("Error: this file has no numeric column")
    print_table(describe(columns), shutil.get_terminal_size().columns)


if __name__ == "__main__":
    main()
