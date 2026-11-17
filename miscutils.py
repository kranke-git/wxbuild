# kranke - January 2026
# Miscellaneous utility functions

import matplotlib.pyplot as plt
import numpy             as np
from   physicsutils      import rh_t2dpt, wind2uv, uv2wind
from   constants         import epw_morph_missing

def shift_tuple( t, new_center ):
    start, end = t
    half_range = (end - start) // 2
    return (new_center - half_range, new_center + half_range)

def swapMonthTmy( tmy3_mod, idxmonth, avgShift = {'dbt': 0, 'rh': 0, 'pres':0, 'u':0, 'v':0, 'at':0}, swapYears = None ):
    """
        Function to assign all the emulated variables to the new dataframe
        Args:
            tmy3_mod (DataFrame): DataFrame containing the TMY3 data to be modified
            idxmonth (list): List of indices corresponding to the month to be modified
            avgShift (dict, optional): Dictionary containing the average shifts for each variable. Defaults to {'dbt': 0, 'rh': 0, 'pres':0, 'u':0, 'v':0, 'at':0}.
            swapYears (list, optional): List of years to swap into the 'Year' column. Defaults to None.
        Returns:    
            DataFrame: Modified TMY3 DataFrame
    """
    
    # Use NaN for calculations and retain the original EPW values where a shift
    # cannot be computed, including winds with only one valid input.
    original = tmy3_mod.loc[idxmonth, list(epw_morph_missing)]
    weather = original.replace(epw_morph_missing, np.nan)
    dbt = weather['dbt']
    weather['dbt'] = (dbt + (dbt - dbt.mean()) * avgShift['at'] + avgShift['dbt']).round(1)
    weather['rh'] = (weather['rh'] + avgShift['rh']).round().clip(1, 100)
    weather['pres'] = (weather['pres'] + avgShift['pres']).round(-1)

    u, v = wind2uv(weather['wspd'], weather['wdir'])
    speed, direction = uv2wind(u + avgShift['u'], v + avgShift['v'])
    weather['wspd'] = speed.round(1)
    weather['wdir'] = direction.round(-1)

    dew_point = rh_t2dpt(weather['dbt'], weather['rh']).round(1).fillna(weather['dpt'])
    weather['dpt'] = np.minimum(dew_point, weather['dbt']).where(weather['dpt'].notna())
    for column in weather:
        tmy3_mod.loc[idxmonth, column] = weather[column].fillna(original[column])

    # If future file, swap the years as well (draw a random year in the future period, that is different from previous month)
    if swapYears is not None:
        if len( swapYears ) != 1:
            prevMonth     = tmy3_mod.loc[ idxmonth, 'Month'  ].unique()[0] - 1
            idxPrevMonth = tmy3_mod.index[tmy3_mod['Month'] == prevMonth]
            if prevMonth > 1 and not idxPrevMonth.empty:
                prevMonthYear = tmy3_mod.loc[ idxPrevMonth, 'Year'  ].unique()[0]
                possibleYears = swapYears[ swapYears != prevMonthYear ]
            else:
                possibleYears = swapYears
                
            # Now draw the random year and assign
            randomYear    = np.random.choice( possibleYears, size=1, replace=True )[ 0 ]
            tmy3_mod.loc[ idxmonth, 'Year'] = randomYear
        else:
            tmy3_mod.loc[ idxmonth, 'Year'] = swapYears[ 0 ]

    return( tmy3_mod )
