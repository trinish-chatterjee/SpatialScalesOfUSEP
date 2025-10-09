import xarray as xr
import numpy as np
from dask.distributed import Client
import os
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
from datetime import timedelta
import pandas as pd
import glob
import json
import re
from itertools import combinations 
from itertools import groupby
import imageio
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from collections import Counter
import time
from itertools import product
from math import radians, degrees, sin, cos, asin, acos, sqrt
from scipy.stats import mannwhitneyu as mannwhitneyu
from scipy import stats
import calendar
from scipy.stats import percentileofscore
from pathlib import Path
from scipy.stats import rankdata

import warnings
warnings.filterwarnings("ignore")
import requests

import sys  
import importlib
PrecipFigures = importlib.import_module('PrecipFigures')
ExtremePrecipHelperFunctions = importlib.import_module('ExtremePrecipHelperFunctions')

# Reload A Module
def modulereload(modulename):
    import importlib
    importlib.reload(modulename)
modulereload(ExtremePrecipHelperFunctions)

output_dir = 'IMERG'
os.makedirs(output_dir, exist_ok=True)
IMERG_with_percentiles_file_path = os.path.join(output_dir, f'IMERG_combined_percentiles_coarsened.nc4')

def make_masked_dataset(p):
    print(f'Making {p}!')
    percentile_ds_masked = complete_ds.where(complete_ds.percentile >= p)
    percentile_ds_masked.to_netcdf(f'../Intermediate_Datasets/IMERG_with_climinfo_percentages_masked_{int(p*10)}.nc')
    print(f"Done with {p}!")
make_masked_dataset(95)