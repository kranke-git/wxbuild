"""Radiation morphing following Rodrigues et al. (2023), doi:10.1016/j.buildenv.2023.110104."""

import numpy as np
import pandas as pd

from constants import epw_morph_missing


def solar_geometry(data, latitude, longitude, timezone):
    """Calculate hourly solar geometry from local standard time."""
    # Use one calendar for solar geometry, independent of the sampled TMY years.
    dates = pd.to_datetime({'year': 2000, 'month': data['Month'], 'day': data['Day']})
    hour = data['Hour'] - 0.5
    day_of_year = dates.dt.dayofyear - (dates.dt.month > 2)
    angle = 2 * np.pi / 365 * (day_of_year - 1 + (hour - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(angle) - 0.032077 * np.sin(angle)
        - 0.014615 * np.cos(2 * angle) - 0.040849 * np.sin(2 * angle)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(angle) + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle) + 0.000907 * np.sin(2 * angle)
        - 0.002697 * np.cos(3 * angle) + 0.00148 * np.sin(3 * angle)
    )
    solar_time = (hour + (longitude - 15 * timezone) / 15 + equation_of_time / 60) % 24
    lat = np.radians(latitude)
    offset = np.sin(lat) * np.sin(declination)
    amplitude = np.cos(lat) * np.cos(declination)
    midpoint = offset + amplitude * np.cos(np.radians(15 * (solar_time - 12)))
    altitude = np.degrees(np.arcsin(midpoint.clip(-1, 1)))
    # Average the projection across the hour, including partial daylight hours.
    projection = sum(
        (offset + amplitude * np.cos(np.radians(15 * (solar_time + step - 12)))).clip(lower=0)
        for step in (-0.375, -0.125, 0.125, 0.375)
    ) / 4
    extraterrestrial = 1367 * (1 + 0.033 * np.cos(2 * np.pi * day_of_year / 365))
    horizontal = extraterrestrial * projection

    return dates, hour, solar_time, altitude, projection, extraterrestrial, horizontal


def morph_radiation(data, shortwave_shifts, cloud_shifts, latitude, longitude, timezone, baseline_weather=None):
    """Apply monthly CMIP6 deltas to an hourly EPW after temperature morphing.

    Shortwave deltas are in W/m² and cloud deltas in percentage points.
    EPW radiation is in Wh/m² over the hour ending at the recorded hour.
    When supplied, baseline_weather contains the unmorphed rows on the same index.
    """
    month = data['Month']
    fields = ['ghi', 'dni', 'dhr']
    original = data[fields].where(data[fields].ge(0) & data[fields].lt(9999))
    baseline = original['ghi'].groupby(month).transform('mean')
    target = (baseline + month.map(shortwave_shifts)).clip(lower=0)
    # Scale all three components together to preserve the baseline split.
    # Months without a usable GHI profile have no basis for a scaling factor.
    factor = (target / baseline.where(baseline > 0)).fillna(1)
    shortwave = original.mul(factor, axis=0)
    needs_split = original['ghi'].notna() & original[['dni', 'dhr']].isna().any(axis=1)
    if needs_split.any():
        dni, diffuse = decompose_shortwave(shortwave['ghi'], data, latitude, longitude, timezone)
        shortwave.loc[needs_split, 'dni'] = dni.loc[needs_split]
        shortwave.loc[needs_split, 'dhr'] = diffuse.loc[needs_split]
    data[fields] = shortwave.round().fillna(9999)

    cloud_delta = month.map(cloud_shifts) / 10
    total = data['skyCover']
    opaque = data['skyCoverOp']
    valid_total = total.between(0, 10) & cloud_delta.notna()
    # Match Java's nearest-integer rounding, with ties rounded upward.
    future_total = np.floor((total + cloud_delta).clip(0, 10) + 0.5)
    opaque_share = (opaque / total.where(total > 0)).where(total.ne(0), 0.5)
    future_opaque = np.floor(future_total * opaque_share + 0.5).clip(0, future_total)
    data['skyCover'] = future_total.where(valid_total, total)
    data['skyCoverOp'] = future_opaque.where(valid_total & opaque.between(0, 10), opaque)

    recalculate_infrared(data, baseline_weather)


def decompose_shortwave(ghi, data, latitude, longitude, timezone):
    """Estimate both shortwave components when the baseline split is missing."""
    dates, hour, solar_time, altitude, projection, extraterrestrial, horizontal = solar_geometry(
        data, latitude, longitude, timezone
    )

    # Ridley, Boland & Lauret (2010) diffuse fraction model (FWG ref. 44).
    clearness = (ghi / horizontal.where(horizontal > 0)).clip(0, 1)
    day_horizontal = horizontal.where(ghi.notna()).groupby(dates).transform('sum')
    daily = (ghi.groupby(dates).transform('sum') / day_horizontal.where(day_horizontal > 0)).clip(0, 1)
    previous = clearness.shift().where(dates.eq(dates.shift()) & hour.diff().eq(1))
    following = clearness.shift(-1).where(dates.eq(dates.shift(-1)) & hour.diff(-1).eq(-1))
    persistence = (previous.add(following) / 2).fillna(previous).fillna(following).fillna(clearness)
    predictors = -5.38 + 6.63 * clearness + 0.006 * solar_time - 0.007 * altitude + 1.75 * daily + 1.31 * persistence
    diffuse_fraction = 1 / (1 + np.exp(predictors))
    dni = (ghi * (1 - diffuse_fraction) / projection.where(projection > 0)).clip(upper=extraterrestrial)
    dni = dni.where((ghi > 0) & (projection > 0), 0).where(ghi.notna())
    diffuse = ghi - dni * projection
    return dni, diffuse


def estimate_infrared(data):
    """Estimate horizontal infrared from temperature, dew point and opaque sky cover."""
    # Clark–Allen clear-sky emissivity with Walton's opaque cloud correction.
    dry_bulb = data['dbt'].replace(epw_morph_missing['dbt'], np.nan) + 273.15
    dew_point = data['dpt'].replace(epw_morph_missing['dpt'], np.nan) + 273.15
    opaque = data['skyCoverOp'].where(data['skyCoverOp'].between(0, 10))
    clear_emissivity = 0.787 + 0.764 * np.log(dew_point.where(dew_point > 0) / 273.15)
    emissivity = clear_emissivity * (1 + 0.0224 * opaque - 0.0035 * opaque**2 + 0.00028 * opaque**3)
    return 5.6697e-8 * emissivity * dry_bulb.where(dry_bulb > 0)**4


def recalculate_infrared(data, baseline_weather=None):
    """Apply a modeled change to baseline HIRI when available."""
    future = estimate_infrared(data)
    if baseline_weather is None:
        data['hiri'] = future.round().fillna(data['hiri'])
        return

    baseline_hiri = baseline_weather['hiri'].where(baseline_weather['hiri'].between(0, 9999, inclusive='left'))
    change = future - estimate_infrared(baseline_weather)
    anchored = (baseline_hiri + change).clip(lower=0).round()
    # Keep valid baseline values when there is no change or no usable delta.
    anchored = anchored.where(change.notna() & change.ne(0), baseline_hiri)
    data['hiri'] = anchored.where(baseline_hiri.notna(), future.round()).fillna(9999)


def resample_radiation(data, baseline, historical, rng, latitude, longitude, timezone):
    """Sample three-day solar and cloud blocks matched to the simulated dry bulb."""
    radiation = ['ghi', 'dni', 'dhr']
    cloud = ['skyCover', 'skyCoverOp']
    fields = ['Month', 'Day', 'Hour', 'dbt', *radiation, *cloud]
    observed = [source.loc[:, fields].assign(donor=i) for i, source in enumerate(historical)]
    donors = pd.concat([*observed, baseline.loc[:, fields].assign(donor=-1)], ignore_index=True)
    valid = (
        donors[radiation].ge(0).all(axis=1) & donors[radiation].lt(9999).all(axis=1)
        & donors[cloud].ge(0).all(axis=1) & donors[cloud].le(10).all(axis=1)
        & donors['dbt'].between(-90, 70)
    )
    donors = donors.loc[valid].sort_values(['Month', 'donor', 'Day', 'Hour']).reset_index(drop=True)
    sampled = []
    for month, target in data.groupby('Month', sort=False):
        pool = donors.loc[donors['Month'] == month].reset_index(drop=True)
        calendar_hours = ((pool['Day'] - 1) * 24 + pool['Hour'] - 1).to_numpy()
        donor_ids = pool['donor'].to_numpy()
        temperatures = pool['dbt'].to_numpy()
        days = target['Day'].drop_duplicates().to_numpy()
        for first in range(0, len(days), 3):
            block = target.loc[target['Day'].isin(days[first:first + 3])]
            hours = ((block['Day'] - 1) * 24 + block['Hour'] - 1).to_numpy()
            offsets = hours - hours[0]
            starts = np.flatnonzero(
                (np.abs(calendar_hours - hours[0]) <= 7 * 24)
                & (calendar_hours % 24 == hours[0] % 24)
                & (np.arange(len(pool)) + offsets[-1] < len(pool))
            )
            positions = starts[:, None] + offsets
            complete = (
                (calendar_hours[positions] == calendar_hours[starts, None] + offsets).all(axis=1)
                & (donor_ids[positions] == donor_ids[starts, None]).all(axis=1)
            )
            positions = positions[complete]
            if not len(positions):
                raise ValueError(f'No valid radiation block near month {month}, day {block["Day"].iloc[0]}')
            from_amy = donor_ids[positions[:, 0]] >= 0
            if from_amy.any():
                positions = positions[from_amy]
            errors = np.mean((temperatures[positions] - block['dbt'].to_numpy())**2, axis=1)
            closest = np.argsort(errors, kind='stable')[:3]
            donor = pool.iloc[positions[rng.choice(closest)]].copy()
            donor.index = block.index
            sampled.append(donor)

    sample = pd.concat(sampled).reindex(data.index)
    _, _, _, _, source_projection, _, source_horizontal = solar_geometry(sample, latitude, longitude, timezone)
    _, _, _, _, target_projection, target_normal, target_horizontal = solar_geometry(data, latitude, longitude, timezone)
    # Preserve observations for identical dates. For shifted dates, transfer the
    # clearness and diffuse fraction to the target solar geometry.
    shifted = sample['Day'] != data['Day']
    clearness = (sample['ghi'] / source_horizontal.where(source_projection > 0)).clip(0, 1).fillna(0)
    ghi = (clearness * target_horizontal).round()
    diffuse_fraction = (sample['dhr'] / sample['ghi'].where(sample['ghi'] > 0)).clip(0, 1).fillna(1)
    dni = (ghi * (1 - diffuse_fraction) / target_projection.where(target_projection > 0)).clip(upper=target_normal).fillna(0)
    data['ghi'] = sample['ghi'].where(~shifted, ghi)
    data['dni'] = sample['dni'].where(~shifted, dni.round())
    data['dhr'] = sample['dhr'].where(~shifted, (ghi - dni * target_projection).round())
    data[cloud] = sample[cloud]
    # The original illuminance and sky luminance describe the source TMY sky.
    data[['ghiL', 'dniL', 'dhrL']] = 999999
    data['zL'] = 9999
    data['hiri'] = 9999
    recalculate_infrared(data)
