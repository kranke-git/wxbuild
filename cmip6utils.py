# kranke - January 2026
# Script to define a set of CMIP6-related utilities

from pathlib import Path

import numpy  as np
import xarray as xr
from   physicsutils  import dpt2q, q2dpt
from   constants     import epw_morph_missing

def CalcGlobalDT( cmipdir, model, member, histperiod, futperiod, futexp ):
    """_summary_

    Args:
        cmipdir (_type_): _description_
        model (_type_): _description_
        member (_type_): _description_
        histperiod (_type_): _description_
        futperiod (_type_): _description_
        futexp (_type_): _description_

    Raises:
        ValueError: _description_

    Returns:
        _type_: _description_
    """
    def annual_temperatures( experiment, start, end ):
        path = f"{cmipdir}/{experiment}_Concatenated_tas_{model}_{member}_Amon_GlobalAverages_AnnualAverages.nc"
        with xr.open_dataset( path ) as dataset:
            years = dataset.time.dt.year
            return dataset['tas'].isel( time=(years >= start) & (years <= end) ).load()

    start, end = histperiod[0], histperiod[-1]
    baseline = []
    if start <= 2014:
        baseline.append( annual_temperatures( 'historical', start, min(end, 2014) ) )
    if end >= 2015:
        baseline.append( annual_temperatures( 'ssp245', max(start, 2015), end ) )
    histVal = xr.concat( baseline, dim="time" ).mean( dim="time" ).values[0,0]
    if np.isnan( histVal ):
        raise ValueError(f"Historical data for {model} is not available for the specified period {histperiod}.")
    futVal = annual_temperatures( futexp, futperiod[0], futperiod[-1] ).mean( dim="time" ).values[0,0]
    # Calculate the delta global temperature
    deltaTG      = futVal - histVal
    return deltaTG

def readPatternCoefficient( path, lat, lon ):
    """Read the slope at the nearest latitude and circular longitude."""
    with xr.open_dataset( path ) as dataset:
        longitudes = dataset['lon'].values
        distance = np.abs( (longitudes - lon + 180) % 360 - 180 )
        # Match xarray's nearest lookup by preferring the larger coordinate on ties.
        nearest_lon = longitudes[distance == distance.min()].max()
        return dataset['slope'].sel( lon=nearest_lon ).sel( lat=lat, method='nearest' ).values

def getPatternCoefficients( cmipdir, experiments, realization, grid, month, locCoords, verbose = False, morph_radiation = False ):
    coefs     = {}
    variables       = [ 'tas', 'uas', 'vas', 'ps', 'huss', 'tasmax', 'tasmin', 'hurs' ] 
    if morph_radiation:
        variables += ['rsds', 'clt']
    for variable in variables:
        n4file  = f"{cmipdir}/PatternScalingCoefficients_{variable}_{experiments}_{realization}_{grid}_M{month}.nc"
        if variable in ('rsds', 'clt') and not Path(n4file).is_file():
            raise FileNotFoundError(f"Radiation morphing requires the CMIP6 coefficient file {n4file}")
        pscoef  = readPatternCoefficient( n4file, **locCoords )
        if variable in ('rsds', 'clt') and not np.isfinite(pscoef).all():
            raise ValueError(f"Invalid local {variable} coefficient in {n4file}")
        coefs[ variable ] = pscoef
    # Print the coefficients if verbose is True
    
    if verbose:
        print( f"Coefficients as follows: {coefs}" )
    # Return coefficients
    return coefs

def calculateShift( coefs, deltaTG, tmy3M ):
    avgShift           = {}
    avgShift[ 'dbt' ]  = coefs[ 'tas']   * deltaTG
    avgShift[ 'pres' ] = coefs[ 'ps' ]   * deltaTG
    avgShift[ 'u' ]    = coefs[ 'uas' ]  * deltaTG
    avgShift[ 'v' ]    = coefs[ 'vas' ]  * deltaTG
    avgShift[ 'rh' ]   = coefs[ 'hurs' ] * deltaTG
    
    # Figure out dewpoint
    # avgP      = currentPres
    # avgDPT    = currentDpt
    # avgQ      = dpt2q( avgDPT , avgP / 100 )
    # newQ      = avgQ + coefs['huss'] * deltaTG
    # newP      = avgP + coefs['ps']   * deltaTG
    # newDPT    = q2dpt( newQ, newP / 100 )
    # avgShift[ 'dpt' ] = newDPT - avgDPT
    
    # diurnal temperature range
    dtasmax    = deltaTG * coefs['tasmax']
    dtasmin    = deltaTG * coefs['tasmin']
    dbt = tmy3M['dbt'].replace(epw_morph_missing['dbt'], np.nan)
    daily = dbt.groupby(tmy3M['date'])
    daily_range = (daily.max() - daily.min()).mean()
    avgShift['at'] = (dtasmax - dtasmin) / daily_range if daily_range > 0 else 0

    return avgShift
