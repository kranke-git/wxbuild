"""Washington Dulles, five stations or seven stations, 2040–2060. Each point represents one monthly climatology."""
import argparse
import calendar
from zipfile import ZipFile
from io import StringIO
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
variables = {
    "tas": ("Mean temperature", "°C", (.5, 6)),
    "tasmax": ("Daily maximum temperature", "°C", (.5, 6)),
    "tasmin": ("Daily minimum temperature", "°C", (.5, 6)),
    "dtr": ("Diurnal temperature range", "°C", (-1.7, 1.1)),
    "hurs": ("Relative humidity", "pp", (-8, 8)),
    "ps": ("Surface pressure", "hPa", (-1, 2)),
    "uas": ("Eastward wind", "m/s", (-.65, .45)),
    "vas": ("Northward wind", "m/s", (-.25, .5)),
    "rsds": ("Surface shortwave radiation", "W/m²", (-15, 15)),
    "clt": ("Cloud cover", "pp", (-9, 4)),
}
sites = {"Washington__USA": "Washington Dulles", "Singapore__Singapore": "Singapore",
         "Cairo__Egypt": "Cairo", "Madrid__Spain": "Madrid", "Helsinki__Finland": "Helsinki"}
seven_sites = {**sites, "Seattle_WA_USA": "Seattle-Tacoma", "Boston__MA__USA": "Boston Logan"}
zones = {"Singapore__Singapore": "0A", "Cairo__Egypt": "2B", "Madrid__Spain": "3B",
         "Washington__USA": "4A", "Seattle_WA_USA": "4C", "Boston__MA__USA": "5A",
         "Helsinki__Finland": "6A"}
pooled_limits = {"tas": (0, 7.5), "tasmin": (0, 8.5), "tasmax": (0, 8),
                 "dtr": (-5, 3.5), "hurs": (-17, 8), "ps": (-5, 3.5),
                 "uas": (-1.55, .9), "vas": (-1.15, .85),
                 "rsds": (-22, 23), "clt": (-17, 6.5)}
models = {"CanESM5": "o", "INM-CM4-8": "s", "MPI-ESM1-2-LR": "^"}
scenarios = {"ssp126": ("SSP1–2.6", "#1976bb"), "ssp245": ("SSP2–4.5", "#008976"),
             "ssp370": ("SSP3–7.0", "#df8421"), "ssp585": ("SSP5–8.5", "#b33c68")}


def paper_panel(df, var, name, unit, limits, locations):
    """Single-panel comparison with embedded Computer Modern glyphs."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, AutoMinorLocator

    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "cmr10",
                         "axes.formatter.use_mathtext": True, "svg.fonttype": "path",
                         "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    units = {"°C": r"{}^\circ\mathrm{C}", "W/m²": r"\mathrm{W\,m^{-2}}",
             "m/s": r"\mathrm{m\,s^{-1}}", "hPa": r"\mathrm{hPa}", "pp": r"\mathrm{pp}"}
    u = units[unit]
    fig = plt.figure(figsize=(8.6, 9.9))
    ax = fig.add_axes([.149, .233, .811, .811*8.6/9.9])
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.set_title(name + r" $\; (2040\!-\!2060)$", fontsize=22, pad=13)
    ax.set_xlabel(r"CMIP6 anomaly $[" + u + "]$", fontsize=21, labelpad=5)
    ax.set_ylabel(r"Pattern-scaled anomaly $[" + u + "]$", fontsize=21, labelpad=5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        axis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=17, pad=6)
    ax.tick_params(which="major", length=6, width=.9)
    ax.tick_params(which="minor", length=3)
    ax.set_axisbelow(True)
    ax.grid(color=".88", lw=.55)
    for spine in ax.spines.values():
        spine.set_color(".32")
    ax.plot(limits, limits, "--", color="black", lw=1.25, zorder=1)
    labels = {}
    for (model, ssp), group in df.groupby(["model", "scenario"]):
        points = ax.scatter(group.cmip6_change, group.scaled_change, marker=models[model],
                            s=35, facecolors="none", edgecolors=scenarios[ssp][1],
                            linewidths=1.05, alpha=.84)
        gid = f"points-{len(labels)}"
        points.set_gid(gid)
        labels[gid] = [f"{locations[r.location]} · {calendar.month_name[r.month]} · {model} · {scenarios[ssp][0]} | CMIP6 {r.cmip6_change:.3f} {unit} | Scaled {r.scaled_change:.3f} {unit} | Error {r.error:+.3f} {unit}" for r in group.itertuples()]

    x, y = df.cmip6_change, df.scaled_change
    err = y - x
    r2 = 1 - (err**2).sum() / ((x - x.mean())**2).sum()
    digits = 3 if var in ("uas", "vas", "dtr") else 2
    bias_digits = 4 if abs(err.mean()) < .5 * 10**(-digits) else digits
    stats = [(r"$r$", f"{x.corr(y):.3f}"), (r"$R^2$", f"{r2:.3f}"),
             ("MAE", f"{err.abs().mean():.{digits}f}" + r"\," + u),
             ("Mean bias", f"{err.mean():+.{bias_digits}f}" + r"\," + u)]
    for i, (label, value) in enumerate(stats):
        level = .229 - i*.059
        ax.text(.535, level, label, transform=ax.transAxes, fontsize=16, va="center")
        ax.text(.97, level, f"${value}$", transform=ax.transAxes, fontsize=16,
                va="center", ha="right")

    colors = [Line2D([], [], lw=2.8, color=c, label=label.replace("–", "-"))
              for label, c in scenarios.values()]
    markers = [Line2D([], [], ls="", marker=m, ms=8, color="black", mfc="none", label=model)
               for model, m in models.items()]
    markers.append(Line2D([], [], ls="--", color="black", lw=1.25, label="1:1"))
    for handles, height in [(colors,.119), (markers,.072)]:
        legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52,height),
                            ncol=4, fontsize=15, edgecolor=".5", framealpha=1, fancybox=False,
                            handlelength=1.25, handletextpad=.42, columnspacing=1, borderpad=.32)
        legend.get_frame().set_linewidth(.65)
    fig.text(.52,.024,rf"Relative to piControl $\quad n={len(df)}\quad$ ({len(locations)} stations, 12 months, 4 SSPs, 3 models)",
             ha="center", fontsize=13)
    metrics = {"variable": var, "units": unit, "n": len(df), "r": x.corr(y),
               "R2": r2, "MAE": err.abs().mean(), "mean_bias": err.mean()}
    return fig, labels, metrics


def plot(var, png_only, pooled=False, pdf=None, seven=False):
    name, unit, limits = variables[var]
    axis_unit = "percentage points" if unit == "pp" else unit
    precision = 3 if var in ("uas", "vas", "dtr") else 2
    locations = sites if pooled else {"Washington__USA": sites["Washington__USA"]}
    if seven:
        locations = {key: f"{seven_sites[key]} ({zones[key]})" for key in zones}
    suffix = "_seven" if seven else ""
    station = pd.read_csv(root / f"comparison_2040_2060{suffix}.csv")
    expected = pd.MultiIndex.from_product([locations, models, scenarios, range(1, 13)])
    prefix = "five_stations" if pooled else "washington"
    if seven:
        prefix = "seven_stations"
    out = root / f"{prefix}_{var}_scatter_2050"
    df = station[(station.variable == var) & station.location.isin(locations)].copy()
    if pooled:
        limits = pooled_limits[var]
    if var == "ps":
        df[["cmip6_change", "scaled_change", "error"]] /= 100
    assert df.set_index(["location", "model", "scenario", "month"]).index.sort_values().equals(expected.sort_values())
    assert df.start_year.eq(2040).all() and df.end_year.eq(2060).all()
    x, y = df.cmip6_change, df.scaled_change
    assert np.isfinite([x,y]).all()
    err = y - x
    np.testing.assert_allclose(err, df.error, atol=1e-8)
    ink = "#162f43"
    plt.rcParams.update({"text.color":ink, "axes.labelcolor":ink, "xtick.color":ink,
                         "ytick.color":ink, "pdf.fonttype":42, "svg.fonttype":"none"})
    if pooled:
        margin = .035 * (limits[1] - limits[0])
        limits = (min(limits[0], x.min()-margin, y.min()-margin),
                  max(limits[1], x.max()+margin, y.max()+margin))
        fig, labels, metrics = paper_panel(df, var, name, unit, limits, locations)
    else:
        fig = plt.figure(figsize=(10, 7.7))
        ax = fig.add_axes([.095, .115, .61, .61*10/7.7])
        where = "across five stations" if pooled else "at Washington Dulles"
        fig.text(.047,.945,f"{name} change {where}", weight="bold", size=19)
        fig.text(.047,.902,"2040–2060 relative to piControl    /    12 months × 4 scenarios × 3 models", size=12)
        ax.set_position([.095,.11,.57,.57*10/7.7])
        assert min(x.min(), y.min()) > limits[0] and max(x.max(), y.max()) < limits[1]
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_xlabel(f"Direct CMIP6 change ({axis_unit})", fontsize=12, labelpad=9)
        ax.set_ylabel(f"Pattern-scaled change ({axis_unit})", fontsize=12, labelpad=9)
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7ec", lw=.8)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.plot(limits,limits,"--",color="#586c7a",lw=1.35,zorder=1)
        labels = {}
        for (model,ssp), group in df.groupby(["model","scenario"]):
            points = ax.scatter(group.cmip6_change, group.scaled_change, marker=models[model],
                                color=scenarios[ssp][1],s=25 if pooled else 59, edgecolors="white",
                                linewidths=.35 if pooled else .65, alpha=.72 if pooled else .86)
            gid = f"points-{len(labels)}"
            points.set_gid(gid)
            labels[gid] = [f"{locations[r.location]} · {calendar.month_name[r.month]} · {model} · {scenarios[ssp][0]} | CMIP6 {r.cmip6_change:.2f} {unit} | Scaled {r.scaled_change:.2f} {unit} | Error {r.error:+.2f} {unit}" for r in group.itertuples()]

        legend = fig.add_axes([.705,.11,.28,.74], xlim=(0,1), ylim=(0,1))
        legend.axis("off")
        for top, title, items in [(.97,"Scenario",[(name,"o",c) for name,c in scenarios.values()]),
                                  (.64,"Model",[(m,marker,ink) for m,marker in models.items()])]:
            legend.text(0,top,title,weight="bold",size=12)
            for i,(label,marker,color) in enumerate(items):
                level=top-.061*(i+1)
                legend.scatter(.043,level,marker=marker,color=color,s=54)
                legend.text(.13,level,label,size=11,va="center")
        legend.plot([0,.17],[.373,.373],"--",color="#586c7a",lw=1.35)
        legend.text(.21,.373,"Perfect agreement",va="center",size=11)
        legend.text(0,.269,"Prediction error",weight="bold",size=12)
        for i,(label,value) in enumerate([("Mean absolute",err.abs().mean()),("Root mean square",np.sqrt((err**2).mean())),("Mean bias",err.mean())]):
            if abs(value) < .5 * 10**(-precision):
                value = 0.0
            level=.205-i*.065
            legend.text(0,level,label,size=10.5)
            legend.text(.93,level,f"{value:.{precision}f} {unit}",size=11,ha="right",weight="bold")
    if pooled:
        fig.savefig(out.with_suffix(".png"), dpi=350)
        fig.savefig(out.with_suffix(".pdf"))
        if pdf is not None:
            pdf.savefig(fig)
    elif png_only:
        fig.savefig(out.with_suffix(".png"), dpi=200)
        plt.close(fig)
        return out.with_suffix(".png")
    else:
        for ext in (".png",".pdf"):
            fig.savefig(out.with_suffix(ext),dpi=200)

    # Provide month and exact pairing on hover without shifting overlapping points.
    svg = StringIO()
    fig.savefig(svg,format="svg")
    ns = "{http://www.w3.org/2000/svg}"
    ET.register_namespace("", ns[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.fromstring(svg.getvalue())
    for gid, tips in labels.items():
        nodes = tree.findall(f".//*[@id='{gid}']//{ns}use")
        if not nodes:
            nodes = tree.findall(f".//*[@id='{gid}']//{ns}path")
        assert len(nodes) == len(tips), (gid,len(nodes),len(tips))
        for node, tip in zip(nodes,tips):
            node.set("class","point")
            node.set("pointer-events", "all")
            ET.SubElement(node,ns+"title").text=tip
    if pooled:
        plt.close(fig)
        return out.with_suffix(".png"), ET.tostring(tree, encoding="unicode"), metrics
    html = """<!doctype html><meta charset="utf-8"><title>Washington Dulles temperature projections</title>
    <style>body{font:16px sans-serif;text-align:center;color:#162f43}svg{max-width:100%;height:auto;max-height:88vh}
    .point:hover{stroke:#142d3e!important;stroke-width:2px!important;cursor:crosshair}</style>
    <p>Hover over a point for its month, model, scenario and temperature changes.</p>"""
    out.with_suffix(".html").write_text(html + ET.tostring(tree,encoding="unicode"))

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-png", action="store_true", help="Render and zip all ten PNGs")
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--seven-stations", action="store_true", help="Include Seattle and Boston")
    pool.add_argument("--five-stations", action="store_true", help="Pool all stations for each variable")
    args = parser.parse_args()
    if args.five_stations or args.seven_stations:
        title = "Seven stations" if args.seven_stations else "Five stations"
        stem = "seven_stations_scatter_2050" if args.seven_stations else "five_stations_scatter_2050"
        options = "".join(f'<option>{name}</option>' for name, _, _ in variables.values())
        page = ["""<!doctype html><meta charset="utf-8"><title>""" + title + """ · 2050</title>
        <style>body{font:16px sans-serif;text-align:center;color:#162f43}svg{max-width:100%;height:auto;max-height:86vh}
        select{font:inherit;padding:5px}.point:hover{stroke:#142d3e!important;stroke-width:2px!important;cursor:crosshair}</style>
        <label>Variable <select onchange="document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==this.selectedIndex)">"""
        + options + "</select></label><p>Hover over a point to identify the station, month, model and scenario.</p>"]
        with PdfPages(root / f"{stem}.pdf") as pdf, ZipFile(
            root / f"{stem}.zip", "w") as archive:
            summaries = []
            for i, var in enumerate(variables):
                path, svg, metrics = plot(var, False, pooled=True, pdf=pdf, seven=args.seven_stations)
                summaries.append(metrics)
                archive.write(path.with_suffix(".pdf"), path.with_suffix(".pdf").name)
                archive.write(path, path.name)
                # Scope marker and clipping references to the individual figure.
                svg = svg.replace('id="', f'id="{var}-').replace('href="#', f'href="#{var}-').replace('url(#', f'url(#{var}-')
                page.extend(["<section hidden>" if i else "<section>", svg, "</section>"])
            if args.seven_stations:
                summary_path = root / f"{stem}.csv"
                pd.DataFrame(summaries).to_csv(summary_path, index=False, float_format="%.8g")
                archive.write(summary_path, summary_path.name)
        (root / f"{stem}.html").write_text("".join(page))
    elif args.all_png:
        with ZipFile(root / "washington_scatter_2050.zip", "w") as archive:
            for var in variables:
                path = plot(var, True)
                archive.write(path, path.name)
    else:
        plot("tas", False)
