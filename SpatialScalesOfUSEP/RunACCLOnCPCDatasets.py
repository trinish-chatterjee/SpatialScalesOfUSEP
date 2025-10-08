import glob
import importlib
import numpy as np
import os
import sys  
import xarray as xr

ACCL = importlib.import_module('ACCL')

input_dir = "CPCUnified"
test_percentiles = [90, 95, 97.5, 99]
for t in test_percentiles:
    CPC_file_path_masked_with_percentages = os.path.join(input_dir, f'CPC_Unified_1980-2024_with_climinfo_percentages_masked_p{int(t*10)}.nc')
    output_file = os.path.join(input_dir, f'CPC_Unified_1980-2024_Raw_ACCL_p{int(t*10)}.nc')
    if not os.path.exists(CPC_file_path_masked_with_percentages):
        raise FileNotFoundError(f'{output_file} not found!')
    if not os.path.exists(output_file):
        print(f"Running ACCL on {CPC_file_path_masked_with_percentages}")
        ds = xr.open_dataset(CPC_file_path_masked_with_percentages)  
        clusters, _ = ACCL.run_ACCL(ds, 400)
        print("Writing Output...")
        clusters.to_netcdf(output_file)
        print(f"Done with {output_file} !")
    else:
        print(f"Already have {output_file} ! Skipping...")

