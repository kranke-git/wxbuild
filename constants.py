# kranke - January 2026
# Script to define the main project-wide constants

epw_colnames  = [ "Year", "Month", "Day", "Hour", "Minute", "flag", "dbt", "dpt", "rh", "pres", "ehr", "ednr", "hiri", "ghi", "dni", "dhr",
                "ghiL", "dniL", "dhrL", "zL", "wdir", "wspd", "skyCover", "skyCoverOp", "vis", "ceilH", "wx", "wxC", "precW",
                "aod", "snowDepth", "snowDays", "alb", "precip", "precipQ"]
months_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# EPW missing-value codes for the fields modified by morphing.
epw_morph_missing = {"dbt": 99.9, "dpt": 99.9, "rh": 999, "pres": 999999, "wdir": 999, "wspd": 999}
