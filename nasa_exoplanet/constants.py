"""Constant values for NASA Exoplanet project."""

EXOPLANET_ARCHIVE_SYNC = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST_BASE = "https://mast.stsci.edu/api/v0"
HORIZONS_API = "https://ssd-api.jpl.nasa.gov/horizons.api"
NASA_OPEN_BASE = "https://api.nasa.gov"

# Clean, backslash-free queries (Oracle parser was choking on literal '\' characters)
KEPLER_QUERY = (
    "select kepoi_name, koi_disposition, koi_score, koi_period, koi_prad, "
    "koi_teq, koi_insol, koi_model_snr, koi_tce_plnt_num, "
    "koi_steff, koi_slogg, koi_smet, koi_kepmag, "
    "koi_depth, koi_duration, koi_impact "
    "from cumulative where koi_disposition is not null"
)

TESS_QUERY = (
    "select tfopwg_disp, toi_created, toi_period, toi_prad, "
    "toi_insol, toi_model_snr, toi_depth, toi_dur, "
    "st_teff, st_logg, st_met, st_tmag, st_rad, st_mass, "
    "toi_impact, toi_eccen from toi where tfopwg_disp is not null"
)

# Revised minimal fallback without rarely failing columns
TESS_QUERY_MIN = (
    "select tfopwg_disp, toi_period, toi_prad, toi_depth, toi_dur, "
    "st_teff, st_logg, st_tmag from toi where tfopwg_disp is not null"
)

# Prioritized column sets for adaptive TESS querying (largest -> smallest)
TESS_COLUMN_PRIORITIES = [
    ["tfopwg_disp","toi_created","toi_period","toi_prad","toi_insol","toi_model_snr","toi_depth","toi_dur","st_teff","st_logg","st_met","st_tmag","st_rad","st_mass","toi_impact","toi_eccen"],
    ["tfopwg_disp","toi_period","toi_prad","toi_model_snr","toi_depth","toi_dur","st_teff","st_logg","st_met","st_tmag"],
    ["tfopwg_disp","toi_period","toi_prad","toi_depth","toi_dur","st_teff","st_logg","st_tmag"],
    ["tfopwg_disp","toi_period","toi_prad","st_tmag"]
]

K2_QUERY = (
    "select epic_name, k2c_disp, k2c_period, k2c_ror, "
    "k2c_depth, k2c_dur, k2c_model_snr, "
    "st_teff, st_logg, st_metfe, st_rad, st_mass, "
    "k2c_impact, k2c_eccen from k2candidates where k2c_disp is not null"
)
