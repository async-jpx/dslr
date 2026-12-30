"""histogram.py - which course has a homogeneous score distribution
between all four houses?

Usage: python3 histogram.py [datasets/dataset_train.csv]

"Homogeneous" means the four houses score alike: the same average and the same
spread, so their four histograms sit on top of each other.
"""

import sys

import matplotlib.pyplot as plt

from toolkit import stats
from toolkit.charts import COLORS, add_legend, clean_axes, save_and_show
from toolkit.data import HOUSES, DataError, courses, houses_of, known, read_csv, scores_by_house

BINS = 25


def difference_between_houses(scores, houses):
    """How different the four houses are in one course. 0 = identical.

    (highest house average - lowest) + (highest house std - lowest), divided by
    the std of the whole course so that courses on different scales compare.
    """
    groups = scores_by_house(scores, houses).values()
    averages = [stats.mean(group) for group in groups]
    spreads = [stats.std(group) for group in groups]
    gap = (stats.maximum(averages) - stats.minimum(averages)
           + stats.maximum(spreads) - stats.minimum(spreads))
    return gap / stats.std(known(scores))


def rank_courses(columns, houses):
    """All courses with their difference, the most homogeneous first."""
    differences = [(difference_between_houses(scores, houses), name)
                   for name, scores in columns.items()]
    return sorted(differences)


def draw(columns, houses, ranking):
    figure, grid = plt.subplots(3, 5, figsize=(16, 9))
    cells = list(grid.flat)
    for axes, (difference, name) in zip(cells, ranking):
        groups = scores_by_house(columns[name], houses)
        low = stats.minimum(known(columns[name]))
        high = stats.maximum(known(columns[name]))
        for house in HOUSES:
            # density=True compares shapes fairly: the houses differ in size.
            axes.hist(groups[house], bins=BINS, range=(low, high), density=True,
                      color=COLORS[house], alpha=0.45)
        clean_axes(axes)
        axes.set_yticks([])
        axes.set_title(f"{name}\ndifference {difference:.2f}", fontsize=9,
                       fontweight="bold" if name == ranking[0][1] else "normal")
        axes.set_xlabel("score", fontsize=7)
    for axes in cells[len(ranking):]:
        axes.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[h], alpha=0.6) for h in HOUSES]
    add_legend(figure, handles, loc="lower right", bbox_to_anchor=(0.98, 0.12))
    figure.suptitle(f"Most homogeneous course: {ranking[0][1]} "
                    "(first chart; the houses differ more and more after it)",
                    fontsize=13)
    figure.tight_layout()
    return figure


def main():
    if len(sys.argv) > 2:
        sys.exit("Usage: python3 histogram.py [dataset_train.csv]")
    path = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    try:
        table = read_csv(path)
        columns, houses = courses(table), houses_of(table)
    except DataError as error:
        sys.exit(f"Error: {error}")

    ranking = rank_courses(columns, houses)
    print("Difference between the four houses (0 = identical):")
    for difference, name in ranking:
        print(f"  {difference:5.2f}  {name}")
    print(f"Answer: {ranking[0][1]}")
    save_and_show(draw(columns, houses, ranking), "histogram.png")


if __name__ == "__main__":
    main()
