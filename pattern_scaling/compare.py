"""Match Svante monthly means to wxbuild's local pattern and global temperature files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "epwdata" / "cmip6"
MODELS = ["CanESM5", "INM-CM4-8", "MPI-ESM1-2-LR"]
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
VARS = "tas tasmin tasmax ps hurs uas vas clt rsds".split()
STATIONS = {
    "Singapore__Singapore": (1.36780, 103.9826),
    "Helsinki__Finland": (60.31700, 24.96300),
    "Cairo__Egypt": (30.12200, 31.40600),
    "Washington__USA": (38.97670, -77.48580),
    "Madrid__Spain": (40.46700, -3.55600),
}


SEVEN_STATIONS = {
    **STATIONS,
    "Seattle_WA_USA": (47.444, -122.314),
    "Boston__MA__USA": (42.361, -71.010),
}


def get_inputs(start, end, stations=STATIONS):
    global_tas = []
    patterns = []
    for model in MODELS:
        for scenario in SSPS:
            path = ROOT / model / (
                f"{scenario}_Concatenated_tas_{model}_MAVG_Amon_GlobalAverages_AnnualAverages.nc"
            )
            with xr.open_dataset(path) as ds:
                tas = ds.tas.sel(time=slice(str(start), str(end)))
                np.testing.assert_array_equal(tas.time.dt.year, np.arange(start, end + 1))
                global_tas.append((model, scenario, np.mean(tas.values.astype(float))))
        for var in VARS:
            for month in range(1, 13):
                path = ROOT / model / (
                    f"PatternScalingCoefficients_{var}_{'-'.join(SSPS)}_MAVG_r180x90_M{month}.nc"
                )
                with xr.open_dataset(path) as ds:
                    for loc, (lat, lon) in stations.items():
                        cell = ds.sel(lat=lat, lon=lon % 360, method="nearest")
                        patterns.append((
                            model, var, month, loc, int(cell.lon.item()), int(cell.lat.item()),
                            ds.climatology.units, cell.climatology.item(), cell.slope.item(),
                            cell.taspi.item()
                        ))
    return (
        pd.DataFrame(global_tas, columns=["model", "scenario", "global_tas_K"]),
        pd.DataFrame(patterns, columns=(
            "model variable month location grid_lon grid_lat units pi_climatology slope taspi_K"
        ).split()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-year", type=int, default=2060, choices=[2060, 2100])
    parser.add_argument("--seven-stations", action="store_true")
    args = parser.parse_args()
    stations = SEVEN_STATIONS if args.seven_stations else STATIONS
    suffix = "_seven" if args.seven_stations else ""
    end = args.end_year
    start = end - 20
    global_tas, patterns = get_inputs(start, end, stations)
    print(patterns.groupby("model").taspi_K.agg(["min", "max"]))
    print(patterns.groupby("variable").units.unique())
    print(global_tas)
    raw = pd.read_csv(HERE / f"cmip6_{start}_{end}{suffix}.csv")
    keys = ["model", "scenario", "location", "month"]
    expected = pd.MultiIndex.from_product([MODELS, SSPS, stations, range(1, 13), VARS])
    assert raw.set_index(keys + ["variable"]).index.sort_values().equals(expected.sort_values())
    assert raw.start_year.eq(start).all() and raw.end_year.eq(end).all()
    df = raw.merge(global_tas, validate="many_to_one").merge(patterns, validate="many_to_one")
    assert len(df) == len(raw) and np.isfinite(df.select_dtypes("number")).all().all()
    tmax = df[df.variable == "tasmax"].set_index(keys)
    tmin = df[df.variable == "tasmin"].set_index(keys)
    dtr = tmax.copy()
    for field in ["cmip6_mean", "pi_climatology", "slope"]:
        dtr[field] = tmax[field] - tmin[field]
    dtr["variable"] = "dtr"
    assert (dtr.cmip6_mean > 0).all()
    df = pd.concat([df, dtr.reset_index()], ignore_index=True)
    df["global_change_K"] = df.global_tas_K - df.taspi_K
    df["cmip6_change"] = df.cmip6_mean - df.pi_climatology
    df["scaled_change"] = df.slope * df.global_change_K
    df["error"] = df.scaled_change - df.cmip6_change
    df["abs_error"] = df.error.abs()
    for axis in ["model", "scenario"]:
        group = [key for key in keys if key != axis] + ["variable"]
        df[axis + "_abs_deviation"] = (
            df.cmip6_change - df.groupby(group).cmip6_change.transform("mean")
        ).abs()
    assert np.isfinite(df.select_dtypes("number")).all().all()
    print(df.groupby("variable").abs_error.agg(["size", "mean", "max"]))
    df.to_csv(HERE / f"comparison_{start}_{end}{suffix}.csv", index=False, float_format="%.10g")
