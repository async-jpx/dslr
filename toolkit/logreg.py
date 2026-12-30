"""One-vs-all logistic regression, trained with gradient descent.

The idea in four steps:

1. One model per house answers a yes/no question: "is this student in MY house?"
2. A model gives each course a weight (theta) and adds up weight x score.
3. The sigmoid turns that sum into a probability between 0 and 1.
4. The student goes to the house whose model gives the highest probability.

Shapes used below: m students, n courses.
    X      (m, n + 1)   one row per student; the first column is all 1s (the bias)
    y      (m,)         1 if the student is in the house, else 0
    theta  (n + 1,)     the weights that training looks for
"""

import numpy as np

from toolkit import stats
from toolkit.data import HOUSES, DataError, known

LEARNING_RATE = 1.0   # size of each step downhill
ITERATIONS = 2000     # number of steps


def sigmoid(z):
    """g(z) = 1 / (1 + e^-z): squeeze any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # clip avoids an overflow


def cost(theta, X, y):
    """How wrong the model is (the J(theta) of the subject). Lower is better.

        J = -1/m * sum( y*log(h) + (1 - y)*log(1 - h) )

    A confident wrong answer costs a lot, a confident right one almost nothing.
    """
    m = len(y)
    h = np.clip(sigmoid(X @ theta), 1e-15, 1 - 1e-15)  # log(0) does not exist
    return -(y @ np.log(h) + (1 - y) @ np.log(1 - h)) / m


def gradient(theta, X, y):
    """The slope of the cost for each weight (the derivative in the subject).

        dJ/dtheta_j = 1/m * sum( (h - y) * x_j )

    `X.T @ (h - y)` computes that sum for every weight j at once.
    """
    m = len(y)
    h = sigmoid(X @ theta)
    return X.T @ (h - y) / m


def gradient_descent(X, y, learning_rate=LEARNING_RATE, iterations=ITERATIONS):
    """Start from zero and take small steps against the slope, so downhill.

    Every step uses all the students: this is batch gradient descent.
    """
    theta = np.zeros(X.shape[1])
    for _ in range(iterations):
        theta = theta - learning_rate * gradient(theta, X, y)
    return theta


def learn_scaling(columns, features):
    """Mean and std of each course, measured on the training students only."""
    scaling = {}
    for name in features:
        scores = known(columns[name])
        spread = stats.std(scores)
        if not spread > 0:  # also true when std is "not a number"
            raise DataError(f"'{name}' needs at least two different scores")
        scaling[name] = {"mean": stats.mean(scores), "std": spread}
    return scaling


def build_matrix(columns, features, scaling):
    """Turn the chosen courses into the matrix X.

    Standardisation: z = (score - mean) / std. All courses then use the same
    scale, so none dominates just because its numbers are bigger, and gradient
    descent converges fast. A missing score becomes 0, the course average.
    """
    m = len(columns[features[0]])
    X = np.ones((m, len(features) + 1))  # column 0 stays at 1: the bias
    for j, name in enumerate(features, start=1):
        average, spread = scaling[name]["mean"], scaling[name]["std"]
        for i, score in enumerate(columns[name]):
            X[i, j] = 0.0 if score is None else (score - average) / spread
    return X


def train(columns, houses, features):
    """Train the four models. Return everything that prediction needs."""
    scaling = learn_scaling(columns, features)
    X = build_matrix(columns, features, scaling)
    weights, costs = {}, {}
    for house in HOUSES:
        y = np.array([1.0 if h == house else 0.0 for h in houses])  # one vs all
        theta = gradient_descent(X, y)
        weights[house] = theta.tolist()
        costs[house] = float(cost(theta, X, y))
    model = {"features": list(features), "scaling": scaling, "weights": weights}
    return model, costs


def predict(columns, model):
    """The most probable house of each student."""
    X = build_matrix(columns, model["features"], model["scaling"])
    probabilities = {house: sigmoid(X @ np.array(theta))
                     for house, theta in model["weights"].items()}
    answers = []
    for i in range(len(X)):
        best_house = None
        for house in probabilities:
            if (best_house is None
                    or probabilities[house][i] > probabilities[best_house][i]):
                best_house = house
        answers.append(best_house)
    return answers
