from pathlib import Path
import matplotlib

# use backend so the script runs only in the terminal; this ensures that
# figures are saved and not opened in seperate windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

"""
Determine file locations, where to save output figures.
"""
# find directory containing this script (root)
ROOT = Path(__file__).resolve().parent

# store figures in /figures/
OUTPUT = ROOT / "figures"

# create folder if not already exists
OUTPUT.mkdir(exist_ok=True)

# load csv into pd dataframe
df = pd.read_csv(ROOT / "results.csv")

"""
Map csv titles to figure labels, give labels consistent colors and markers.
"""
# use the labels from the csv's attack column
attacks = ["fgsm", "pgd", "cw", "onepixel"]

# convert csv labels to figure labels
names = {
    "fgsm": "FGSM",
    "pgd": "PGD",
    "cw": "C&W",
    "onepixel": "One-Pixel"
}

# give labels consistent colors
# FGSM -> blue
# PGD -> orange
# C&W -> green
# One-Pixel -> purple
colors = {
    "fgsm": "#0072B2",
    "pgd": "#D55E00",
    "cw": "#009E73",
    "onepixel": "#CC79A7"
}

# give attack types consistent marker shapes
# FGSM -> circle
# PGD -> square
# C&W -> triangle
# One-Pixel -> diamond
markers = {
    "fgsm": "o",
    "pgd": "s",
    "cw": "^",
    "onepixel": "D"
}

"""
Figure configuration (fonts and borders) and save function
"""
# defaults used for all figures
plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

def save_figure(fig, name):
    """
    Saves a given figure (fig) as a PDF and a PNG, then releases its memory.
    """
    # save as pdf and trim whitespace around figure
    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    # save as PNG at 300 dpi, trim whitespace
    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    # release memory
    plt.close(fig)

"""
Create figure 1: Base accuracy without any filtering
"""
# group by attack and keep first value from each of these groups
baselines = df.groupby("attack")["attacked_acc"].first()

# convert accuracies to percentages
values = [100 * df["clean_acc"].iloc[0]]

# add unfilitered accuracy for each attack
values += [100 * baselines[attack] for attack in attacks]

# create matching labels for 5 bars
labels = ["Clean"] + [names[attack] for attack in attacks]

# create figure 1 with plotting area
fig, ax = plt.subplots(figsize=(3.5, 2.7))

# draw bars. Clean accuracy is grey and each attack uses its corresponding
# color.
bars = ax.bar(
    labels,
    values,
    color=["#555555"] + [colors[attack] for attack in attacks]
)

# put label specifying numerical accuracy above each attack/clean run
ax.bar_label(
    bars,
    labels=[f"{value:.2f}" for value in values],
    padding=3
)

# label y axis
ax.set_ylabel("Classification Accuracy, %")

# leave space above bars for labels
ax.set_ylim(0, 105)

# set y ticks at 0, 20, 40, 60, 80, and 100
ax.set_yticks(range(0, 101, 20))

# put grid lines behind the bars
ax.set_axisbelow(True)

# faint horizontal grid lines
ax.grid(axis="y", alpha=0.2)

# adjust spacing to prevent clipping of labels
fig.tight_layout()

# save as pdf and png using save function
save_figure(fig, "attack_baselines")

"""
Create figure 2: Accuracies as the filter strength changes for each attack
"""
# list of tuples (filter name, panel title, x-axis label, whether to reverse
# x-axis)
panels = [
    ("jpeg", "JPEG Compression", "JPEG Quality", True),
    ("bit_depth", "Bit-Depth Reduction", "Bits Per Channel", True),
    ("blur_3x3", "Guassian Blur (3x3)", "Number of Passes", False),
    ("blur_5x5", "Guassian Blur (5x5)", "Number of Passes", False),
    ("median", "Median Filtering", "Neighborhood Width, in Pixels", False)
]

# 6 plotting areas in 3 rows and 2 columns. all panels get shared
# y-axis scale. only 5 are actually used, the 6th is hidden.
fig, axes = plt.subplots(
    3,
    2,
    figsize=(7.2, 5.4),
    sharey=True
)

# pair each panel with configuration from above
for ax, (family, title, xlabel, reverse) in zip(axes.flat, panels):
    # select csv rows for this filter family
    subset = df[df["transform"] == family]

    # filtered clean accuracy for each attack
    clean = (
        subset.drop_duplicates("intensity").sort_values("intensity")
    )

    # clean image accuracy after filtering (black dashed line to distinguish
    # from attack curves)
    ax.plot(
        clean["intensity"],
        100 * clean["clean_after_transform"],
        color="black",
        marker="x",
        linestyle="--",
        label="Clean"
    )

    # one curve for each attack
    for attack in attacks:
        # select attack's rows and sort by intensity
        data = (
            subset[subset["attack"] == attack].sort_values("intensity")
        )

        # plot accuracy after filtering
        ax.plot(
            data["intensity"],
            100 * data["attacked_after_transform"],
            color=colors[attack],
            marker=markers[attack],
            markersize=4,
            label=names[attack]
        )

    # add panel title and x-axis label
    ax.set_title(title)
    ax.set_xlabel(xlabel)

    # set x ticks at every filter setting
    ax.set_xticks(sorted(subset["intensity"].unique()))

    # use 0% - 100% scale for y-axis
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))

    # add faint background grid lines
    ax.grid(alpha=0.2)

    # display larger settings on left and smaller on right for JPEG and
    # bit-depth
    if reverse:
        ax.invert_xaxis()

# hide plotting areas that do not have a filter (should only be one)
# hides the bottom right panel for 5 filters in 6 panel grid
for unused_ax in axes.flat[len(panels):]:
    unused_ax.set_visible(False)

# label left panels' y-axes
for ax in axes[:, 0]:
    ax.set_ylabel("Classification Accuracy (%)", fontsize=8)

# get line symbols and labels from first panel
handles, labels = axes[0, 0].get_legend_handles_labels()

# create one legend for all four panels
fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=5,
    frameon=False
)

# arrange panels with space at the bottom for legend
fig.tight_layout(rect=(0, 0.08, 1, 1))

# save as pdf and png
save_figure(fig, "filter_strength")

# output where outpput files were saved
print(f"Figures saved to: {OUTPUT}")
