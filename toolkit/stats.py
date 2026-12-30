"""Statistics written by hand.

The subject forbids ready-made functions (count, mean, std, min, max,
percentile...), so each one is a plain loop here. Every function expects a
list of numbers with the missing values already removed.
"""

import math


def count(values):
    total = 0
    for _ in values:
        total += 1
    return total


def mean(values):
    """The average: add everything up, then divide by how many there are."""
    n = count(values)
    if n == 0:
        return math.nan
    total = 0.0
    for value in values:
        total += value
    return total / n


def std(values):
    """Standard deviation: how far the values usually are from the mean.

        std = sqrt( sum of (value - mean)^2 / (n - 1) )

    We divide by n - 1 and not n because the data is a sample, and a sample
    slightly underestimates the real spread. pandas does the same.
    """
    n = count(values)
    if n < 2:
        return math.nan
    average = mean(values)
    total = 0.0
    for value in values:
        total += (value - average) ** 2
    return math.sqrt(total / (n - 1))


def minimum(values):
    smallest = math.nan
    for i, value in enumerate(values):
        if i == 0 or value < smallest:
            smallest = value
    return smallest


def maximum(values):
    largest = math.nan
    for i, value in enumerate(values):
        if i == 0 or value > largest:
            largest = value
    return largest


def percentile(values, percent):
    """The value that `percent` % of the data is below. 50 is the median.

    Sort the values, then walk `percent` % of the way along the list. When
    that lands between two values, take the matching point between them.
    Example: the median of [1, 2, 3, 4] is halfway from 2 to 3, so 2.5.
    """
    n = count(values)
    if n == 0:
        return math.nan
    ordered = sorted(values)
    position = (n - 1) * percent / 100
    below = math.floor(position)
    above = math.ceil(position)
    fraction = position - below
    return ordered[below] + (ordered[above] - ordered[below]) * fraction


def correlation(xs, ys):
    """Pearson correlation: do two courses move together?

    +1: when one goes up, the other always goes up in proportion.
     0: no straight-line link.
    -1: when one goes up, the other always goes down in proportion.

    Students who miss either score (None) are skipped.
    """
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    mean_x = mean([x for x, _ in pairs])
    mean_y = mean([y for _, y in pairs])
    together = spread_x = spread_y = 0.0
    for x, y in pairs:
        together += (x - mean_x) * (y - mean_y)
        spread_x += (x - mean_x) ** 2
        spread_y += (y - mean_y) ** 2
    if spread_x == 0 or spread_y == 0:
        return math.nan
    return together / math.sqrt(spread_x * spread_y)
