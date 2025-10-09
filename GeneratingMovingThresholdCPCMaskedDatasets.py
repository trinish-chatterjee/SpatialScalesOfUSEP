import xarray as xr
import numpy as np
import warnings
import sys  
sys.path.insert(1, '../../Packages')
import importlib
ExtremePrecipHelperFunctions = importlib.import_module('ExtremePrecipHelperFunctions')
PrecipFigures = importlib.import_module('PrecipFigures')

warnings.filterwarnings("ignore")

# --- Load & pre-process ---
ds = xr.open_dataset('../Raw_Datasets/CPC_Raw/CPC_Unified_1948-2024_with_climinfo.nc')
precip = ds.precip.sel(time=slice('1980-01-01', '2024-12-31'))

# Mask light rain to NaN (keep exactly your rule)
precip = precip.where(precip >= 1)

time_index = precip.time.to_index()       # pandas.DatetimeIndex
years = time_index.year.values
unique_years = np.unique(years)           # e.g., 1980..2024