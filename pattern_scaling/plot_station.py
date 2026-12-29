"""Compare monthly climate anomalies at the five stations for 2050 or 2100."""
import argparse
from pathlib import Path
from io import BytesIO

from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--year", type=int, choices=[2050, 2100], default=2100)
parser.add_argument("--all", action="store_true", help="Export all variables and a combined PDF")
parser.add_argument("--stations", action="store_true", help="Export all five station summaries and detailed plots")
parser.add_argument("--paper", action="store_true", help="Publication figures for all ten variables")
paper_sites = {"washington": ("Washington__USA", "Washington Dulles"),
               "boston": ("Boston__MA__USA", "Boston Logan")}
parser.add_argument("--station", choices=paper_sites, default="washington", help="Station for --paper")
args = parser.parse_args()
if args.station != "washington" and not args.paper:
    parser.error("--station requires --paper")
site_id, site_name = paper_sites[args.station]
suffix = "_seven" if args.station == "boston" else ""
year = args.year
start, end, period = (2040, 2060, "Mid-century") if year == 2050 else (2080, 2100, "End-of-century")
data = pd.read_csv(here / f"comparison_{start}_{end}{suffix}.csv")
assert data.start_year.eq(start).all() and data.end_year.eq(end).all()
source = data
# Display name, unit of change and common vertical limits for the two panels.
variables = {
    "tas": ("Mean temperature", "°C", (0, 8)),
    "tasmax": ("Daily maximum temperature", "°C", (0, 8)),
    "tasmin": ("Daily minimum temperature", "°C", (0, 8)),
    "dtr": ("Diurnal temperature range", "°C", (-2, 1.2)),
    "hurs": ("Relative humidity", "percentage points", (-12, 9)),
    "uas": ("Eastward wind", "m/s", (-.7, .7)),
    "vas": ("Northward wind", "m/s", (-.25, .8)),
    "ps": ("Surface pressure", "hPa", (-2, 2.6)),
    "rsds": ("Downwelling shortwave radiation", "W/m²", (-10, 30)),
    "clt": ("Cloud cover", "percentage points", (-14, 5)),
}
models = ["CanESM5", "INM-CM4-8", "MPI-ESM1-2-LR"]
ssps = ["ssp126", "ssp245", "ssp370", "ssp585"]
names = dict(zip(ssps, ["SSP1–2.6", "SSP2–4.5", "SSP3–7.0", "SSP5–8.5"]))
methods = [("cmip6_change", "Direct CMIP6", "#3475ad"),
           ("scaled_change", "Pattern scaling", "#188573")]
ink = "#172f42"
plt.rcParams.update({"text.color": ink, "axes.titlecolor": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})


def format_mean(value):
    return f"{value:.2f}" if abs(value) >= .005 else "0.00"


sites = {"Washington__USA": "Washington Dulles", "Singapore__Singapore": "Singapore Changi",
         "Helsinki__Finland": "Helsinki Vantaa", "Cairo__Egypt": "Cairo International",
         "Madrid__Spain": "Madrid Barajas"}

if args.stations:
    selected = data[(data.scenario == "ssp245") | (data.model == "MPI-ESM1-2-LR")]
    for key, (name, unit, _) in variables.items():
        values = selected.loc[selected.variable == key, ["cmip6_change", "scaled_change"]].to_numpy()
        if key == "ps":
            values /= 100
        lo, hi = min(0, values.min()), max(0, values.max())
        span = hi - lo
        variables[key] = (name, unit, (lo - .05*span if lo < 0 else 0, hi + .16*span))


def draw(var, location="Washington__USA", axes=None):
    compact = axes is not None
    station = source[source.location == location]
    name, unit, (low, high) = variables[var]
    data = station[station.variable == var].copy()
    assert len(data) == 144 and not data.duplicated(["model", "scenario", "month"]).any()
    fields = [field for field, _, _ in methods]
    if var == "ps":
        data[fields] /= 100
    assert np.isfinite(data[fields]).all().all()
    title_text = (f"{period} warming at {sites[location]}" if var == "tas"
                  else f"{name} at {sites[location]}")
    if not compact:
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True, width_ratios=[3, 4])
        fig.subplots_adjust(left=.073, right=.981, top=.735, bottom=.21, wspace=.09)
        fig.text(.038,.916,title_text, weight="bold", size=20 if var == "tas" else 18)
        fig.text(.038,.859,f"Monthly change from piControl, {start}–{end}", size=13)
        fig.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in methods],
                   loc="upper right", bbox_to_anchor=(.986,.95), ncol=2, frameon=False, fontsize=11)

    for ax, title, subset, key, labels in [
        (axes[0], "Models under SSP2–4.5", data[data.scenario == "ssp245"], "model", models),
        (axes[1], "Scenarios in MPI-ESM1-2-LR", data[data.model == "MPI-ESM1-2-LR"], "scenario", ssps),
    ]:
        if not compact:
            ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=12)
        for i, label in enumerate(labels):
            group = subset[subset[key] == label].sort_values("month")
            assert group.month.tolist() == list(range(1,13))
            for dx, (field, _, color) in zip([-.18,.18], methods):
                values = group[field].to_numpy()
                assert low <= values.min() and values.max() < high - .07*(high-low), var
                ax.boxplot(values, positions=[i+dx], widths=.29, patch_artist=True,
                           whis=(0,100), boxprops=dict(facecolor=color,edgecolor=color),
                           capprops=dict(color=color), whiskerprops=dict(color=color,lw=1.3),
                           medianprops=dict(color="white",lw=2))
                ax.scatter(i+dx,values.mean(),marker="D",color=ink,s=12 if compact else 26,edgecolor="white",zorder=4)
                ax.text(i+dx,values.max()+.02*(high-low),format_mean(values.mean()),ha="center",color=color,
                        fontsize=8 if compact else 10,weight="bold")
        ax.set_xticks(range(len(labels)), [names.get(x,x) for x in labels])
        if compact:
            ax.tick_params(labelsize=8)
        ax.set_xlim(-.5,len(labels)-.5)
        ax.set_ylim(low, high)
        if low < 0:
            ax.axhline(0, color="#8195a4", lw=1.1, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dae3ea",lw=.8)
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    if compact:
        return
    axes[0].set_ylabel(f"Change ({unit})", fontsize=12, labelpad=10)
    fig.text(.038,.095,"Each box shows 12 calendar months. Diamonds and numbers give the equally weighted mean of those months.", size=11)
    fig.text(.038,.049,"Boxes span the middle 50%, white lines mark medians and whiskers show the full monthly range. The spread reflects seasonality.",size=10)
    return fig


def overview(location):
    fig, grid = plt.subplots(10, 2, figsize=(14, 20), width_ratios=[3,4], sharey="row")
    fig.subplots_adjust(left=.215, right=.98, top=.918, bottom=.06, wspace=.08, hspace=.34)
    fig.text(.028,.968,f"{sites[location]}  |  {start}–{end}", weight="bold", size=20)
    fig.text(.028,.945,"Monthly changes from piControl", size=13)
    fig.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in methods],
               loc="upper right", bbox_to_anchor=(.985,.984), ncol=2, frameon=False, fontsize=12)
    for ax, title in zip(grid[0], ["Models under SSP2–4.5", "Scenarios in MPI-ESM1-2-LR"]):
        ax.set_title(title, fontsize=14, weight="bold", pad=10)
    short = {"tasmax":"Daily maximum", "tasmin":"Daily minimum", "rsds":"Surface shortwave",
             "dtr":"Diurnal range"}
    for axes, (var, (name, unit, _)) in zip(grid, variables.items()):
        draw(var, location, axes)
        axes[0].text(-.07, .5, short.get(var,name) + chr(10) + unit,
                     ha="right", va="center", transform=axes[0].transAxes, fontsize=11, weight="bold")
    fig.text(.028,.024,"Each box spans the middle 50% of 12 monthly changes. White lines mark medians, diamonds and labels show means, and whiskers show the full range.",size=10)
    return fig


def paper_boxplots(var):
    """Compare paired monthly climatologies at the selected station grid cell."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    name, unit, _ = variables[var]
    units = {"°C": r"{}^\circ\mathrm{C}", "W/m²": r"\mathrm{W\,m^{-2}}",
             "m/s": r"\mathrm{m\,s^{-1}}", "hPa": r"\mathrm{hPa}", "percentage points": r"\mathrm{pp}"}
    rows = source[(source.location == site_id) & (source.variable == var)].copy()
    fields = [field for field, _, _ in methods]
    if var == "ps":
        rows[fields] /= 100
    expected = pd.MultiIndex.from_product([models, ssps, range(1, 13)])
    assert rows.set_index(["model", "scenario", "month"]).index.sort_values().equals(expected.sort_values())
    assert np.isfinite(rows[fields]).all().all()
    panels = [
        ("(a)  Models under SSP2-4.5", rows[rows.scenario == "ssp245"], "model", models),
        ("(b)  Scenarios in MPI-ESM1-2-LR", rows[rows.model == "MPI-ESM1-2-LR"], "scenario", ssps),
    ]
    values = pd.concat([group for _, group, _, _ in panels])[fields].to_numpy()
    lo, hi = min(0, values.min()), max(0, values.max())
    span = hi - lo
    low = lo - .06*span if lo < 0 else 0
    high = hi + .15*span
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.6), sharey=True, width_ratios=(3,4))
    fig.subplots_adjust(left=.084, right=.982, bottom=.235, top=.795, wspace=.068)
    fig.suptitle(name + " at " + site_name + r" $\;(" + str(start) + r"\!-\!" + str(end) + ")$",
                 y=.965, fontsize=23)
    for ax, (title, group, key, categories) in zip(axes, panels):
        ax.set_title(title, pad=13, fontsize=19)
        ax.set_xlim(-.51, len(categories)-.49)
        ax.set_ylim(low, high)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".88", lw=.55)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1,2,2.5,5,10]))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="y", which="both", direction="in", right=True, pad=7, labelsize=17)
        ax.tick_params(axis="y", length=6, width=.9)
        ax.tick_params(axis="x", length=0, pad=9, labelsize=15)
        for spine in ax.spines.values():
            spine.set_color(".32")
        if low < 0:
            ax.axhline(0, lw=.95, color=".42", zorder=1)
        for i, category in enumerate(categories):
            months = group[group[key] == category].sort_values("month")
            assert months.month.tolist() == list(range(1,13))
            for offset, (field, _, color) in zip([-.19,.19], methods):
                vals = months[field].to_numpy()
                x = i + offset
                ax.boxplot(vals, positions=[x], widths=.30, whis=(0,100), manage_ticks=False,
                           patch_artist=True, boxprops=dict(facecolor=color+"18", edgecolor=color, lw=1.8),
                           capprops=dict(color=color, lw=1.45), whiskerprops=dict(color=color, lw=1.45),
                           medianprops=dict(color=color, lw=2.3))
                ax.plot(x, vals.mean(), "D", mfc="white", mec="black", ms=6.4, mew=1.2, zorder=4)
                ax.text(x, vals.max()+.023*span, r"$" + format_mean(vals.mean()) + "$",
                        ha="center", fontsize=14, color=color,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.35))
        ax.set_xticks(range(len(categories)), [names.get(c,c).replace("–","-") for c in categories])
    axes[0].set_ylabel(r"Anomaly relative to piControl $[" + units[unit] + "]$", fontsize=20, labelpad=10)
    handles = [Patch(facecolor=c+"18", edgecolor=c, lw=1.8, label=label) for _, label, c in methods]
    handles += [Line2D([], [], marker="D", ls="", mfc="white", mec="black", ms=7, label="Mean"),
                Line2D([], [], lw=2, color="black", label="Median")]
    legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(.53,.107), ncol=4,
                        fancybox=False, framealpha=1, edgecolor=".5", fontsize=16,
                        handlelength=1.45, handletextpad=.55, columnspacing=1.4, borderpad=.32)
    legend.get_frame().set_linewidth(.65)
    fig.text(.53,.032,"Boxes span the middle 50% of 12 calendar months. Whiskers show the full range. Numbers give the equally weighted monthly means.",
             fontsize=13, ha="center")
    return fig


def export_paper():
    folder = here / f"{args.station}_projections_{year}"
    folder.mkdir(exist_ok=True)
    with plt.rc_context({"mathtext.fontset":"cm", "font.family":"cmr10",
                         "axes.formatter.use_mathtext":True, "text.color":"black",
                         "axes.labelcolor":"black", "axes.titlecolor":"black",
                         "xtick.color":"black", "ytick.color":"black"}), \
            PdfPages(folder.with_suffix(".pdf")) as pdf, \
            ZipFile(folder.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
        for var in variables:
            fig = paper_boxplots(var)
            pdf.savefig(fig)
            for ext in ("png", "pdf"):
                path = folder / f"{args.station}_{var}_{year}.{ext}"
                fig.savefig(path, dpi=350)
                archive.write(path, path.name)
            plt.close(fig)


if args.paper:
    export_paper()
elif args.stations:
    folder = here / f"signed_changes_{year}"
    folder.mkdir(exist_ok=True)
    with PdfPages(folder.with_suffix(".pdf")) as summaries, PdfPages(
        folder / "details.pdf") as details, ZipFile(folder.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
        for location in sites:
            slug = location.split("__")[0].lower()
            fig = overview(location)
            summaries.savefig(fig)
            for ext in ("pdf", "png"):
                path = folder / f"{slug}.{ext}"
                fig.savefig(path, dpi=155)
                archive.write(path, path.name)
            plt.close(fig)
            with PdfPages(folder / f"{slug}_details.pdf") as station_pdf:
                for var in variables:
                    fig = draw(var, location)
                    details.savefig(fig)
                    station_pdf.savefig(fig)
                    for ext in ("pdf", "png"):
                        buf = BytesIO()
                        fig.savefig(buf, format=ext, dpi=170)
                        archive.writestr(f"{slug}/{var}.{ext}",buf.getvalue())
                    plt.close(fig)
            print(slug, flush=True)
elif args.all:
    folder = here / f"washington_{year}"
    folder.mkdir(exist_ok=True)
    target = here / f"washington_all_{year}"
    with PdfPages(target.with_suffix(".pdf")) as pdf, ZipFile(
        target.with_suffix(".zip"), "w", compression=ZIP_DEFLATED
    ) as archive:
        for var in variables:
            fig = draw(var)
            pdf.savefig(fig)
            for ext in ("pdf", "png"):
                path = folder / f"washington_{var}_{year}.{ext}"
                fig.savefig(path, dpi=190)
                archive.write(path, path.name)
            plt.close(fig)
else:
    fig = draw("tas")
    for ext in ("pdf", "png"):
        fig.savefig(here / f"washington_temperature_{year}.{ext}", dpi=190)
    plt.close(fig)
