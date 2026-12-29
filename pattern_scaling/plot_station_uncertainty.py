"""Station uncertainty summaries and monthly Washington Dulles plots."""
import argparse
from calendar import month_abbr
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "washington_uncertainty_2100"
PANELS = {
    "tas": ("Mean temperature", "°C"),
    "tasmax": ("Daily maximum", "°C"),
    "tasmin": ("Daily minimum", "°C"),
    "dtr": ("Diurnal range", "°C"),
    "hurs": ("Relative humidity", "pp"),
    "uas": ("Eastward wind", "m/s"),
    "vas": ("Northward wind", "m/s"),
    "ps": ("Surface pressure", "hPa"),
    "rsds": ("Surface shortwave", "W/m²"),
    "clt": ("Cloud cover", "pp"),
}
METRICS = {
    "model_abs_deviation": ("Model deviation", "#3475ad"),
    "scenario_abs_deviation": ("Scenario deviation", "#df8732"),
    "abs_error": ("Pattern scaling error", "#188573"),
}
INK = "#172f42"
plt.rcParams.update({"text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def load(location="Washington__USA", start=2080, end=2100):
    df = pd.read_csv(HERE / f"comparison_{start}_{end}.csv")
    df = df.loc[df.location.eq(location)].copy()
    assert df.start_year.eq(start).all() and df.end_year.eq(end).all()
    keys = ["variable", "month", "model", "scenario"]
    expected = pd.MultiIndex.from_product([list(PANELS), range(1, 13),
        ["CanESM5", "INM-CM4-8", "MPI-ESM1-2-LR"],
        ["ssp126", "ssp245", "ssp370", "ssp585"]], names=keys)
    assert df.set_index(keys).index.sort_values().equals(expected.sort_values())
    for axis in ["model", "scenario"]:
        other = [k for k in keys if k != axis]
        deviation = (df.cmip6_change - df.groupby(other).cmip6_change.transform("mean")).abs()
        np.testing.assert_allclose(df[axis + "_abs_deviation"], deviation, atol=1e-7)
    np.testing.assert_allclose(df.abs_error, (df.scaled_change - df.cmip6_change).abs(), atol=1e-7)
    df.loc[df.variable == "ps", list(METRICS)] /= 100
    return df


def draw(ax, rows, monthly):
    for i, (field, (_, color)) in enumerate(METRICS.items()):
        if monthly:
            values = [g[field].to_numpy() for _, g in rows.groupby("month")]
            positions = np.arange(12) + (i - 1) * .26
        else:
            values, positions = [rows[field].to_numpy()], [i]
        ax.boxplot(values, positions=positions, widths=.22 if monthly else .57,
                   patch_artist=True, manage_ticks=False, whis=(0,100), showmeans=True,
                   meanprops=dict(marker="D", markersize=4.5, markerfacecolor=INK,
                                  markeredgecolor="white", markeredgewidth=.6),
                   boxprops=dict(facecolor=color, edgecolor=color),
                   capprops=dict(color=color), whiskerprops=dict(color=color),
                   medianprops=dict(color="white", lw=1.5))
    ax.set_xlim(-.55, 11.55 if monthly else 2.55)
    ax.set_xticks(range(12), list(month_abbr)[1:]) if monthly else ax.set_xticks([])
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae3ea", lw=.8)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def header(fig, title, subtitle):
    fig.text(.038, .916, title, size=19, weight="bold")
    fig.text(.038, .856, subtitle, size=12)
    fig.legend(handles=[Patch(facecolor=c, label=l) for l,c in METRICS.values()],
               loc="upper right", bbox_to_anchor=(.985,.96), ncol=3, frameon=False)


def footer(fig):
    fig.text(.038, .077, "Model deviations hold the SSP fixed. Scenario deviations hold the model fixed. "
             "Scaling error is the absolute difference from direct CMIP6.", size=10)
    fig.text(.038, .036, "Boxes span the middle 50%. White lines mark medians, diamonds mark means and whiskers show the full range. "
             "pp = percentage points", size=10)


def summary(df, title, limits=None):
    fig, axes = plt.subplots(2, 5, figsize=(16, 9))
    fig.subplots_adjust(left=.056, right=.98, bottom=.16, top=.73, wspace=.4, hspace=.65)
    header(fig, title,
           "Each box pools 144 absolute deviations across 12 months, 3 models and 4 SSPs. "
           "Ratios divide mean absolute scaling error by each mean deviation.")
    for ax, (var, (name, unit)) in zip(axes.flat, PANELS.items()):
        rows = df[df.variable == var]
        draw(ax, rows, False)
        if limits is not None:
            ax.set_ylim(0, limits[var])
        model, scenario, error = rows[list(METRICS)].mean()
        ax.set_title(f"{name} ({unit})", loc="left", pad=30, weight="bold", fontsize=11)
        ax.text(0, 1.07, f"Model  {error/model:.2f}×     Scenario  {error/scenario:.2f}×",
                transform=ax.transAxes, fontsize=9)
    footer(fig)
    return fig


def figures(df):
    yield "summary", summary(df, "Washington Dulles  |  2080–2100")
    for var, (name, unit) in PANELS.items():
        fig, ax = plt.subplots(figsize=(14, 7))
        fig.subplots_adjust(left=.082, right=.98, bottom=.19, top=.78)
        header(fig, f"{name} at Washington Dulles",
               "2080–2100    /    Monthly changes from piControl    /    3 models × 4 SSPs per box")
        draw(ax, df[df.variable == var], True)
        ax.set_ylabel(f"Absolute deviation ({unit})", labelpad=12, size=12)
        footer(fig)
        yield var, fig


def midcentury_summaries():
    stations = {
        "Washington__USA": "Washington Dulles",
        "Singapore__Singapore": "Singapore Changi",
        "Helsinki__Finland": "Helsinki Vantaa",
        "Cairo__Egypt": "Cairo International",
        "Madrid__Spain": "Madrid Barajas",
    }
    frames = {loc: load(loc, 2040, 2060) for loc in stations}
    limits = pd.concat(frames.values()).groupby("variable")[list(METRICS)].max().max(axis=1) * 1.05
    folder = HERE / "station_summaries_2050"
    folder.mkdir(exist_ok=True)
    with PdfPages(folder.with_suffix(".pdf")) as pdf, ZipFile(
        folder.with_suffix(".zip"), "w", ZIP_DEFLATED
    ) as archive:
        for loc, df in frames.items():
            fig = summary(df, f"{stations[loc]}  |  2040–2060", limits)
            pdf.savefig(fig)
            for ext in ("png", "pdf"):
                path = folder / f"{loc.split('__')[0].lower()}.{ext}"
                fig.savefig(path, dpi=180)
                archive.write(path, path.name)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries-2050", action="store_true", help="Plot all five station summaries")
    if parser.parse_args().summaries_2050:
        midcentury_summaries()
        raise SystemExit(0)
    data = load()
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT.with_suffix(".pdf")) as pdf, ZipFile(OUT.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
        for key, fig in figures(data):
            pdf.savefig(fig)
            for ext in ("png", "pdf"):
                path = OUT / f"{key}.{ext}"
                fig.savefig(path, dpi=180)
                archive.write(path, path.name)
            plt.close(fig)
    print(data.groupby("variable")[list(METRICS)].mean())
