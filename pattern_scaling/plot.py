"""Make the paired uncertainty and error figure from compare.py output."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--end-year", type=int, default=2060, choices=[2060, 2100])
end = parser.parse_args().end_year
start = end - 20
label = 2100 if end == 2100 else 2050
here = Path(__file__).resolve().parent
data = pd.read_csv(here / f"comparison_{start}_{end}.csv")
panels = [
    ("tas", "Mean temperature", "°C"),
    ("tasmax", "Daily maximum", "°C"),
    ("tasmin", "Daily minimum", "°C"),
    ("dtr", "Diurnal range", "°C"),
    ("hurs", "Relative humidity", "pp"),
    ("uas", "Eastward wind", "m/s"),
    ("vas", "Northward wind", "m/s"),
    ("ps", "Surface pressure", "hPa"),
    ("rsds", "Surface shortwave", "W/m²"),
    ("clt", "Cloud cover", "pp"),
]
colors = ["#3475ad", "#df8732", "#188573"]
labels = ["Model deviation", "Scenario deviation", "Pattern scaling error"]
columns = ["model_abs_deviation", "scenario_abs_deviation", "abs_error"]
ink = "#172f42"
plt.rcParams.update({"font.size": 10, "text.color": ink, "ytick.color": ink,
                     "axes.titlecolor": ink, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 5, figsize=(15, 8.5))
fig.subplots_adjust(left=.055, right=.98, bottom=.16, top=.75, wspace=.38, hspace=.59)
title = "Pattern scaling error in 2080–2100" if end == 2100 else "How large is the pattern scaling error in 2050?"
fig.text(.04, .935, title, size=21, weight="bold")
fig.text(.04, .884, f"Absolute deviations in monthly changes from piControl   /   {start}–{end}   /   "
         "5 stations  ×  12 months  ×  3 models  ×  4 scenarios", size=12)
fig.legend(handles=[Patch(facecolor=c, label=l) for c,l in zip(colors,labels)],
           loc="upper right", bbox_to_anchor=(.987,.963), ncol=3, frameon=False)
for ax, (var, title, unit) in zip(axes.flat, panels):
    values = data.loc[data.variable == var, columns] / (100 if var == "ps" else 1)
    model, scenario, error = values.mean()
    ax.set_title(f"{title} ({unit})", loc="left", pad=32, weight="bold", fontsize=11)
    ax.text(0, 1.07, f"Model  {error/model:.2f}×     Scenario  {error/scenario:.2f}×",
            transform=ax.transAxes, fontsize=9)
    boxes = ax.boxplot(values.values, patch_artist=True, widths=.58, whis=(5,95),
                       showfliers=False, showmeans=True,
                       meanprops=dict(marker="D", markersize=4, markerfacecolor=ink,
                                      markeredgecolor="white", markeredgewidth=.6),
                       medianprops=dict(color="white", linewidth=1.6))
    for i, color in enumerate(colors):
        boxes["boxes"][i].set(facecolor=color, edgecolor=color)
        for group in ("caps", "whiskers"):
            for line in boxes[group][2*i:2*i+2]:
                line.set_color(color)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6eb", linewidth=.7)
    ax.set_xticks([])
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.text(.04,.087,"Ratios compare mean absolute error with mean absolute deviation across models "
         "or scenarios. Values below 1 indicate smaller scaling errors.")
fig.text(.04,.049,"Boxes show the middle 50% and medians. Whiskers span the 5th–95th percentiles. "
         "Diamonds mark means. Each box contains 720 values.     pp = percentage points")
for ext in ["pdf","png"]:
    fig.savefig(here / f"boxplots_{label}.{ext}", dpi=180)
