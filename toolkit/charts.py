"""Look and saving of the charts, shared by the three plotting programs."""

import os

import matplotlib.pyplot as plt

from toolkit.data import HOUSES

# Close to the real house colours, and still distinct for colour-blind readers.
COLORS = {
    "Gryffindor": "#c1272d",
    "Hufflepuff": "#e0a100",
    "Ravenclaw": "#2a62c9",
    "Slytherin": "#1f9d6b",
}
# In scatter plots each house also has its own shape.
MARKERS = {"Gryffindor": "o", "Hufflepuff": "s", "Ravenclaw": "^", "Slytherin": "D"}

CHART_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "charts")


def clean_axes(axes):
    """Remove the frame lines that carry no information."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(labelsize=7, colors="#555555")


def add_legend(figure, handles, **options):
    figure.legend(handles, HOUSES, ncol=4, frameon=False, **options)


def save_and_show(figure, file_name):
    """Save the chart as a picture, then open a window if there is a screen."""
    os.makedirs(CHART_FOLDER, exist_ok=True)
    path = os.path.join(CHART_FOLDER, file_name)
    figure.savefig(path, dpi=110, facecolor="white")
    print(f"Chart saved to {path}")
    plt.show()  # does nothing on a machine without a screen
