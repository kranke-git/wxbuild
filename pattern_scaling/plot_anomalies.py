"""Plot direct and scaled signed anomalies for both periods on matching axes."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PERIODS = {2050: (2040, 2060), 2100: (2080, 2100)}
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
PANELS = [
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
METHODS = [("cmip6_change", "Direct CMIP6", "#3475ad"),
           ("scaled_change", "Pattern scaling", "#188573")]
INK = "#172f42"


def load_period(start, end):
    df = pd.read_csv(HERE / f"comparison_{start}_{end}.csv")
    assert df.start_year.eq(start).all() and df.end_year.eq(end).all()
    assert not df.duplicated(["model", "scenario", "location", "month", "variable"]).any()
    fields = ["cmip6_change", "scaled_change", "abs_error"]
    assert np.isfinite(df[fields]).all().all()
    df.loc[df.variable == "ps", fields] /= 100
    return df


def draw_panel(ax, df, var, name, unit):
    rows = df[df.variable == var]
    groups = [rows[rows.scenario == s] for s in SSPS]
    assert all(len(g) == 180 for g in groups)
    for offset, (field, _, color) in zip([-.18, .18], METHODS):
        ax.boxplot([g[field] for g in groups], positions=np.arange(4) + offset,
                   widths=.31, patch_artist=True, whis=(5, 95), showfliers=False,
                   boxprops=dict(facecolor=color, edgecolor=color),
                   capprops=dict(color=color), whiskerprops=dict(color=color),
                   medianprops=dict(color="white", linewidth=1.5))
    ax.axhline(0, color="#758896", lw=1.1, zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ed", lw=.7)
    ax.set_xticks(range(4), ["1–2.6", "2–4.5", "3–7.0", "5–8.5"])
    ax.set_xlim(-.55, 3.55)
    ax.tick_params(length=0, labelsize=9, pad=5, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{name} ({unit})", loc="left", fontsize=11, weight="bold", pad=28)
    ax.text(0, 1.06, f"Change  {rows.cmip6_change.abs().mean():.2f}      Error  {rows.abs_error.mean():.2f}",
            transform=ax.transAxes, size=9)


def make_figures():
    plt.rcParams.update({"text.color": INK, "axes.titlecolor": INK, "pdf.fonttype": 42})
    figures = []
    for label, (start, end) in PERIODS.items():
        df = load_period(start, end)
        fig, axes = plt.subplots(2, 5, figsize=(16, 9))
        figures.append((label, fig, axes.ravel()))
        fig.subplots_adjust(left=.052, right=.98, bottom=.175, top=.765, wspace=.32, hspace=.65)
        fig.text(.035, .935, f"Projected monthly changes from piControl, {start}–{end}",
                 size=20, weight="bold")
        fig.text(.035, .887, "Each pair shows one SSP across 3 models, 5 stations and 12 calendar months. "
                 "The horizontal line marks no change.", size=12)
        fig.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in METHODS],
                   loc="upper right", bbox_to_anchor=(.98, .966), ncol=2, frameon=False, fontsize=12)
        for ax, panel in zip(axes.flat, PANELS):
            draw_panel(ax, df, *panel)
        fig.text(.035,.082,"Boxes show signed anomalies. White lines mark medians, boxes span the middle 50%, "
                 "and whiskers extend to the 5th and 95th percentiles. Each box contains 180 values.", size=10)
        fig.text(.035,.046,"Change is the mean absolute CMIP6 anomaly. Error is the mean absolute difference "
                 "between paired predictions. Both use all four SSPs and the panel units.   pp = percentage points", size=10)
    for pair in zip(*(axes for _, _, axes in figures)):
        limits = np.array([ax.get_ylim() for ax in pair])
        for ax in pair:
            ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())
    for label, fig, _ in figures:
        for ext in ["pdf", "png"]:
            fig.savefig(HERE / f"anomalies_{label}.{ext}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    make_figures()
