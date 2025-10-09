import importlib
import os
import requests
import subprocess
import sys  
import time
import xarray as xr

ExtremePrecipHelperFunctions = importlib.import_module('ExtremePrecipHelperFunctions')

START_YEAR = 1980
END_YEAR = 2025

output_dir = 'CPCUnified'
os.makedirs(output_dir, exist_ok=True)
final_file_path = os.path.join(output_dir, f'CPC_Unified_{START_YEAR}-{END_YEAR}_with_climinfo.nc')

def download_nc_file(year, base_url, output_dir):
    """Downloads a .nc file for the given year from a base URL.
       Returns True if download succeeded (status_code = 200), else False."""
    file_name = os.path.join(output_dir, f"precip.V1.0.{year}.nc")
    file_url = f"{base_url}{year}.nc"

    # Skip if already downloaded
    if os.path.exists(file_name):
        #print(f"Skipping {file_name} (already downloaded)")
        return True

    response = requests.get(file_url, stream=True)
    if response.status_code == 200:
        with open(file_name, "wb") as f:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                f.write(chunk)
        print(f"Downloaded: {file_name} from {file_url}")
        return True
    else:
        print(f"Failed to download {file_name} from {file_url}: status code {response.status_code}")
        return False

def download_and_open(year, urls, output_dir, max_attempts=5, pause_seconds=3):
    """
    Attempt to download (or find) the file precip.V1.0.{year}.nc from one of the urls,
    then open it with xarray. If open fails with OSError, delete it and retry.
    Return the opened xarray.Dataset or raise if couldn't succeed after max_attempts.
    """
    fname = os.path.join(output_dir, f"precip.V1.0.{year}.nc")
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        print(f"[Year {year}] Attempt {attempt}/{max_attempts} — ", end="")

        # Try each URL in turn
        success_download = False
        for base_url in urls:
            if download_nc_file(year, base_url, output_dir):
                success_download = True
                break
        if not success_download:
            print(f" → could not download from any URL; retrying after pause")
            time.sleep(pause_seconds)
            continue

        # Now try opening
        try:
            ds = xr.open_dataset(fname)
            print(f" → opened successfully")
            return ds
        except OSError as e:
            print(f" → open failed with OSError: {e}. Deleting corrupted file and retrying...")
            try:
                os.remove(fname)
            except Exception as del_e:
                print(f"    Could not delete file {fname}: {del_e}")
            time.sleep(pause_seconds)
            continue

    # If we reach here, we failed all attempts
    raise RuntimeError(f"Failed to download + open file for year {year} after {max_attempts} attempts")

if not os.path.exists(final_file_path):    
    print(f"Downloading .nc files from {START_YEAR} to {END_YEAR}...")
    # url_list = [
    #     "https://psl.noaa.gov/thredds/fileServer/Datasets/cpc_us_precip/RT/precip.V1.0.",
    #     "https://psl.noaa.gov/thredds/fileServer/Datasets/cpc_us_precip/precip.V1.0."
    # ]
    url_list = [
        "https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/RT/precip.V1.0.",
        "https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/precip.V1.0."
    ]

    all_data = []
    for year in range(START_YEAR, END_YEAR + 1):
        ds = download_and_open(year, url_list, output_dir, max_attempts=5, pause_seconds=3)
        all_data.append(ds)
        
    print("Combining!")
    merged = xr.concat(all_data, dim = 'time')
    
    print("Combined. Adding Climate Region Information...")
    merged = ExtremePrecipHelperFunctions.attach_US_climreg_info_fast(merged.precip,'CONUS_CLIMATE_DIVISIONS.shp/GIS.OFFICIAL_CLIM_DIVISIONS.shp')
    
    print("Done. Writing...")
    merged.to_netcdf(final_file_path)
    
    print("Written!")

    for ds in all_data:
        try:
            ds.close()
        except Exception:
            pass

    if os.path.exists(final_file_path):
        print("Final merged file created successfully. Deleting yearly .nc files...")
        for year in range(START_YEAR, END_YEAR + 1):
            file_path = os.path.join(output_dir, f"precip.V1.0.{year}.nc")
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"Deleted: {file_path}")
        print("Cleanup complete.")
    else:
        print("Merged file not found — skipping deletion.")
