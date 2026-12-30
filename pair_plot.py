"""pair_plot.py - every course against every other course.

Usage: python3 pair_plot.py [datasets/dataset_train.csv]

Question: which features are you going to use for the logistic regression?
How to read it:
- Diagonal: the histogram of one course. Keep a course when at least one house
  stands apart. Drop it when the four houses overlap.
- Elsewhere: a scatter plot of two courses. If the points form a line, the two
  courses say the same thing, so one of them is enough.
"""

import sys

import matplotlib.pyplot as plt

from toolkit import stats
from toolkit.charts import COLORS, add_legend, save_and_show
from toolkit.data import HOUSES, DataError, courses, houses_of, known, read_csv, scores_by_house


def draw_cell(axes, columns, houses, row_name, column_name):
    if row_name == column_name:
        groups = scores_by_house(columns[row_name], houses)
        low = stats.minimum(known(columns[row_name]))
        high = stats.maximum(known(columns[row_name]))
        for house in HOUSES:
            axes.hist(groups[house], bins=20, range=(low, high), density=True,
                      color=COLORS[house], alpha=0.5)
        return
    points = [(x, y, COLORS[house]) for x, y, house
              in zip(columns[column_name], columns[row_name], houses)
              if x is not None and y is not None]
    axes.scatter([p[0] for p in points], [p[1] for p in points],
                 c=[p[2] for p in points], s=1.5, alpha=0.5, linewidths=0)


def draw(columns, houses):
    names = list(columns)
    size = len(names)
    figure, grid = plt.subplots(size, size, figsize=(18, 18), squeeze=False)
    for i, row_name in enumerate(names):
        for j, column_name in enumerate(names):
            axes = grid[i][j]
            draw_cell(axes, columns, houses, row_name, column_name)
            axes.set_xticks([])
            axes.set_yticks([])
            axes.spines[:].set_color("#cccccc")
            if i == size - 1:
                axes.set_xlabel(column_name.replace(" ", "\n"), fontsize=9)
            if j == 0:
                axes.set_ylabel(row_name.replace(" ", "\n"), fontsize=9,
                                rotation=0, ha="right", va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[h]) for h in HOUSES]
    figure.suptitle("Pair plot of the Hogwarts courses", fontsize=16, y=0.985)
    add_legend(figure, handles, loc="upper center", bbox_to_anchor=(0.5, 0.973),
               fontsize=12)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.945, bottom=0.05,
                           wspace=0.06, hspace=0.06)
    return figure


def main():
    if len(sys.argv) > 2:
        sys.exit("Usage: python3 pair_plot.py [dataset_train.csv]")
    path = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    try:
        table = read_csv(path)
        columns, houses = courses(table), houses_of(table)
    except DataError as error:
        sys.exit(f"Error: {error}")
    save_and_show(draw(columns, houses), "pair_plot.png")


if __name__ == "__main__":
    main()
