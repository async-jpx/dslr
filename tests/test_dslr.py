"""Automatic checks. Run them from the repository root: python3 -m pytest

pandas is used only here, to verify the hand-written statistics.
"""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import describe  # noqa: E402
import histogram  # noqa: E402
import scatter_plot  # noqa: E402
from logreg_train import FEATURES  # noqa: E402
from toolkit import logreg, stats  # noqa: E402
from toolkit.data import (HOUSES, courses, feature_columns, houses_of,  # noqa: E402
                          numeric_columns, read_csv)

TRAIN = os.path.join(ROOT, "datasets", "dataset_train.csv")
TEST = os.path.join(ROOT, "datasets", "dataset_test.csv")


def run(program, *args, folder):
    return subprocess.run([sys.executable, os.path.join(ROOT, program), *map(str, args)],
                          cwd=folder, capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg"})


# --- statistics -------------------------------------------------------------

@pytest.mark.parametrize("path", [TRAIN, TEST])
def test_describe_matches_pandas(path):
    ours = describe.describe(numeric_columns(read_csv(path)))
    expected = pd.read_csv(path).dropna(axis=1, how="all").describe()
    assert list(ours) == list(expected.columns)
    for name, numbers in ours.items():
        assert numbers == pytest.approx(expected[name].tolist(), rel=1e-9, abs=1e-9)


def test_statistics_on_small_lists():
    assert stats.percentile([4, 1, 3, 2], 50) == 2.5
    assert stats.minimum([-3]) == stats.maximum([-3]) == -3
    assert np.isnan(stats.std([5]))
    assert np.isnan(stats.mean([]))
    assert stats.correlation([1, 2, None, 3], [2, 4, 9, 6]) == pytest.approx(1)


def test_describe_program_prints_every_row(tmp_path):
    result = run("describe.py", TRAIN, folder=tmp_path)
    assert result.returncode == 0
    for label in ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]:
        assert f"\n{label} " in result.stdout


# --- answers to the chart questions ----------------------------------------

def test_chart_answers():
    table = read_csv(TRAIN)
    columns, houses = courses(table), houses_of(table)
    assert histogram.rank_courses(columns, houses)[0][1] == "Care of Magical Creatures"
    correlation, first, second = scatter_plot.rank_pairs(columns)[0]
    assert {first, second} == {"Astronomy", "Defense Against the Dark Arts"}
    assert correlation == pytest.approx(-1)


@pytest.mark.parametrize("program", ["histogram.py", "scatter_plot.py", "pair_plot.py"])
def test_chart_programs_run(program, tmp_path):
    result = run(program, TRAIN, folder=tmp_path)
    assert result.returncode == 0, result.stderr
    assert os.path.exists(os.path.join(ROOT, "charts", program.replace(".py", ".png")))


# --- logistic regression ----------------------------------------------------

def test_sigmoid():
    assert logreg.sigmoid(0) == 0.5
    assert logreg.sigmoid(1000) == pytest.approx(1)
    assert logreg.sigmoid(-1000) == pytest.approx(0)


def test_gradient_is_the_slope_of_the_cost():
    """Nudge each weight a little and compare the real slope with the formula."""
    random = np.random.default_rng(0)
    X = np.column_stack([np.ones(30), random.normal(size=(30, 3))])
    y = (random.random(30) > 0.5).astype(float)
    theta = random.normal(size=4)
    formula = logreg.gradient(theta, X, y)
    for j in range(4):
        nudge = np.zeros(4)
        nudge[j] = 1e-6
        slope = (logreg.cost(theta + nudge, X, y) - logreg.cost(theta - nudge, X, y)) / 2e-6
        assert formula[j] == pytest.approx(slope, abs=1e-7)


def test_training_reaches_the_bottom():
    """At the lowest cost the slope is flat, so it should be close to zero."""
    table = read_csv(TRAIN)
    columns, houses = feature_columns(table, FEATURES), houses_of(table)
    model, _ = logreg.train(columns, houses, FEATURES)
    X = logreg.build_matrix(columns, FEATURES, model["scaling"])
    for house in HOUSES:
        y = np.array([float(h == house) for h in houses])
        slope = logreg.gradient(np.array(model["weights"][house]), X, y)
        assert np.abs(slope).max() < 1e-3


def test_accuracy_on_hidden_students():
    """Train on 1200 students and sort the 400 hidden ones."""
    table = read_csv(TRAIN)
    columns, houses = feature_columns(table, FEATURES), houses_of(table)
    model, _ = logreg.train({n: c[:1200] for n, c in columns.items()}, houses[:1200], FEATURES)
    answers = logreg.predict({n: c[1200:] for n, c in columns.items()}, model)
    right = sum(a == h for a, h in zip(answers, houses[1200:]))
    assert right / 400 >= 0.97  # a margin: one group of 400 can be unlucky


def test_train_then_predict(tmp_path):
    assert run("logreg_train.py", TRAIN, folder=tmp_path).returncode == 0
    result = run("logreg_predict.py", TEST, "weights.json", folder=tmp_path)
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "houses.csv").read_text().split("\n")
    assert lines[0] == "Index,Hogwarts House"
    assert lines[-1] == ""
    rows = list(csv.reader(lines[1:-1]))
    assert [row[0] for row in rows] == [str(i) for i in range(400)]
    assert {row[1] for row in rows} <= set(HOUSES)


# --- wrong inputs give a clear message, not a crash --------------------------

def test_bad_inputs(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    broken = tmp_path / "broken.csv"
    broken.write_text("Index,Hogwarts House\n0\n")
    not_weights = tmp_path / "bad.json"
    not_weights.write_text(json.dumps({"features": ["Astronomy"]}))
    commands = [
        ("describe.py",), ("describe.py", "nowhere.csv"), ("describe.py", empty),
        ("describe.py", broken), ("histogram.py", TEST), ("scatter_plot.py", TEST),
        ("pair_plot.py", "nowhere.csv"), ("logreg_train.py", TEST), ("logreg_train.py", broken),
        ("logreg_predict.py", TEST), ("logreg_predict.py", TEST, "nowhere.json"),
        ("logreg_predict.py", TEST, not_weights), ("logreg_predict.py", broken, not_weights),
    ]
    for program, *args in commands:
        result = run(program, *args, folder=tmp_path)
        assert result.returncode != 0, (program, args)
        assert "Traceback" not in result.stderr, (program, args, result.stderr)
        assert result.stderr.startswith(("Error", "Usage")), (program, args)
