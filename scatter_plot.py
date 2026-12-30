"""scatter_plot.py - what are the two features that are similar?

Usage: python3 scatter_plot.py [datasets/dataset_train.csv]

Two courses are similar when one can be deduced from the other. We measure it
with the correlation of every pair, and draw the pair closest to +1 or -1.
"""

import sys

import matplotlib.pyplot as plt

from toolkit import stats
from toolkit.charts import COLORS, MARKERS, add_legend, clean_axes, save_and_show
from toolkit.data import HOUSES, DataError, courses, houses_of, read_csv


def rank_pairs(columns):
    """(correlation, course, course) for each pair, the most similar first."""
    names = list(columns)
    pairs = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            pairs.append((stats.correlation(columns[first], columns[second]),
                          first, second))
    return sorted(pairs, key=lambda pair: abs(pair[0]), reverse=True)


def draw(columns, houses, first, second, correlation):
    figure, axes = plt.subplots(figsize=(9, 6.5))
    handles = []
    for house in HOUSES:
        points = [(x, y) for x, y, h in zip(columns[first], columns[second], houses)
                  if h == house and x is not None and y is not None]
        handles.append(axes.scatter([x for x, _ in points], [y for _, y in points],
                                    s=28, color=COLORS[house], marker=MARKERS[house],
                                    alpha=0.7, edgecolors="white", linewidths=0.4))
    clean_axes(axes)
    axes.set_xlabel(f"{first} score")
    axes.set_ylabel(f"{second} score")
    axes.set_title(f"{first} and {second}: correlation {correlation:.2f}", pad=30)
    axes.legend(handles, HOUSES, ncol=4, frameon=False, loc="lower center",
                bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    return figure


def main():
    if len(sys.argv) > 2:
        sys.exit("Usage: python3 scatter_plot.py [dataset_train.csv]")
    path = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    try:
        table = read_csv(path)
        columns, houses = courses(table), houses_of(table)
    except DataError as error:
        sys.exit(f"Error: {error}")
    if len(columns) < 2:
        sys.exit("Error: at least two courses are needed")

    pairs = rank_pairs(columns)
    print("Most similar pairs (correlation):")
    for correlation, first, second in pairs[:5]:
        print(f"  {correlation:+.3f}  {first} / {second}")
    correlation, first, second = pairs[0]
    print(f"Answer: {first} and {second}")
    save_and_show(draw(columns, houses, first, second, correlation), "scatter_plot.png")


if __name__ == "__main__":
    main()
