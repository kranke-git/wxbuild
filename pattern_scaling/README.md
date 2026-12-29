# Pattern scaling at five wxbuild stations

The downloaded file `cmip6_2040_2060.csv` contains absolute CMIP6 ensemble means
in source units. Each row averages 21 values for one calendar month, with equal
weight for each year from 2040 through 2060. Locations use the coordinates in
the TMY headers on Svante, including Dulles for Washington. Grid longitudes
are degrees east in the range 0 to 360.

To recreate the download from the wxbuild root, run the following with SSH
access to Svante. The Python standard library and CDO are required on Svante.

```sh
ssh pgiani@svante6.mit.edu 'OMP_NUM_THREADS=1 python3 -' < pattern_scaling/extract_svante.py > pattern_scaling/cmip6_2040_2060.csv.part &&
mv pattern_scaling/cmip6_2040_2060.csv.part pattern_scaling/cmip6_2040_2060.csv
```

To rebuild the comparison and figure locally, use the wxbuild environment.

```sh
.venv/bin/python pattern_scaling/compare.py
.venv/bin/python pattern_scaling/plot.py
```

In `comparison_2040_2060.csv`, cmip6_change is the downloaded mean minus
the local piControl climatology. scaled_change is slope times global warming
relative to taspi. Signed error is scaled_change minus cmip6_change.
DTR is tasmax minus tasmin. Temperature differences in K have the same
numerical value in °C. Changes in hurs and clt are percentage points.
Pressure is in Pa in both CSV files and hPa in the figure.

Each absolute model deviation is relative to the mean of the three models
at fixed station, month, variable and scenario. Scenario deviations use
the four scenarios at fixed model. The figure pools the resulting values
with equal weight. The ratios use means of absolute values, including
values outside the whiskers. The 720 values per box are paired across
boxes and are not independent replicates.

The four scenarios also appear in the coefficient fit. The comparison
measures in-sample reconstruction of changes from piControl. It does
not measure errors in present-day to future increments or hourly EPW data.

## End of century

The 2100 figure uses 2080–2100 inclusive, centered on 2090. This preserves
the 21-year averaging length and ends at the last available CMIP6 year.
Run from the wxbuild root to reproduce the second set of files.

```sh
ssh pgiani@svante6.mit.edu 'OMP_NUM_THREADS=1 python3 - --end-year 2100' < pattern_scaling/extract_svante.py > pattern_scaling/cmip6_2080_2100.csv.part &&
mv pattern_scaling/cmip6_2080_2100.csv.part pattern_scaling/cmip6_2080_2100.csv
.venv/bin/python pattern_scaling/compare.py --end-year 2100
.venv/bin/python pattern_scaling/plot.py --end-year 2100
```

The CSV columns and figure statistics are the same for both periods. The
vertical axes scale independently in each panel and period.

## Signed anomalies

Run `.venv/bin/python pattern_scaling/plot_anomalies.py` from the wxbuild
root with both comparison CSVs present. The two anomaly figures share
vertical limits for each variable. Each SSP box pools 180 signed changes
from piControl across stations, months and models. Its spread includes
spatial and seasonal differences. The summaries above each panel use
all 720 paired cases, with absolute values taken before averaging.

## Seven-station scatter plots for 2040–2060

This run adds Seattle–Tacoma and Boston Logan to the five original stations.
The ASHRAE zones in the interactive hover labels come from the supplied city
table. Each pooled plot uses 1,008 monthly changes relative to piControl.
The signed error is the pattern-scaled anomaly minus the CMIP6 anomaly.
R² uses the direct model predictions without fitting a regression line.
The figures are in-sample diagnostics because all four SSPs contributed to
the pattern coefficients.

Run from the wxbuild root to write the seven-station outputs separately.

```sh
ssh pgiani@svante6.mit.edu 'OMP_NUM_THREADS=1 python3 - --seven-stations' < pattern_scaling/extract_svante.py > pattern_scaling/cmip6_2040_2060_seven.csv.part &&
mv pattern_scaling/cmip6_2040_2060_seven.csv.part pattern_scaling/cmip6_2040_2060_seven.csv
.venv/bin/python pattern_scaling/compare.py --seven-stations
.venv/bin/python pattern_scaling/plot_temperature_scatter.py --seven-stations
```
