import numpy as np
import os
import warnings
import xarray as xr
warnings.filterwarnings("ignore")

START_YEAR = 1980
END_YEAR = 2025

output_dir = 'CPCUnified'
os.makedirs(output_dir, exist_ok=True)
CPC_file_path = os.path.join(output_dir, f'CPC_Unified_{START_YEAR}-{END_YEAR}_with_climinfo.nc')
CPC_file_path_with_percentages = os.path.join(output_dir, f'CPC_Unified_{START_YEAR}-{END_YEAR}_with_climinfo_percentages.nc')

if not os.path.exists(CPC_file_path_with_percentages):
    print("Computing CPC File with Percentages...")
    cpc_1day_climinfo = xr.open_dataset(CPC_file_path).precip.sel(time = slice('1980-01-01', '2024-12-31'))
    
    # Remove Drizzle
    cpc_1day_climinfo = cpc_1day_climinfo.where(cpc_1day_climinfo >= 1)
    
    # Create a full-like DataArray to store percentiles
    percentile_np = np.full_like(cpc_1day_climinfo.data, np.nan)
    total_lat = len(cpc_1day_climinfo.lat)
    total_lon = len(cpc_1day_climinfo.lon)
    
    print("Starting percentile calculations for each grid cell...")
    
    for lat_idx in range(total_lat):
        print(f"Processing {lat_idx}, {cpc_1day_climinfo.lat.values[lat_idx]} of {total_lat}")
        for lon_idx in range(total_lon):
            
            # Extract time series for each grid cell
            precip_timeseries = cpc_1day_climinfo[:, lat_idx, lon_idx]
            
            # Create an array to store percentiles, initialized with NaNs
            percentile_array = np.full_like(precip_timeseries, np.nan, dtype=np.float64)
            
            # Drop NaNs to get valid precipitation values
            non_nan_precip = precip_timeseries.dropna(dim="time")
            
            if len(non_nan_precip) > 0:
                # Sort values ONCE
                sorted_vals = np.sort(non_nan_precip)
            
                # Generate equally spaced percentiles
                empirical_cdf = np.linspace(0, 100, len(sorted_vals))
            
                # Compute interpolated percentiles
                interpolated_percentiles = np.interp(non_nan_precip, sorted_vals, empirical_cdf)
            
                # Map computed percentiles back to their original time indices
                percentile_array[~np.isnan(precip_timeseries)] = interpolated_percentiles
                
                percentile_np[:, lat_idx, lon_idx] = percentile_array
    
    percentile_da = xr.DataArray(
        percentile_np,
        coords=cpc_1day_climinfo.coords,
        dims=cpc_1day_climinfo.dims,
        attrs=cpc_1day_climinfo.attrs  # Preserve attributes
    )
    
    # Save the results
    percentile_ds = percentile_da.to_dataset(name="percentile")
    complete_ds = xr.merge([cpc_1day_climinfo, percentile_ds])

    complete_ds.to_netcdf(CPC_file_path_with_percentages)
    print("Saved the percentiles file to", CPC_file_path_with_percentages)

def make_masked_dataset(p):
    CPC_file_path_masked_with_percentages = os.path.join(output_dir, f'CPC_Unified_1980-2024_with_climinfo_percentages_masked_p{int(p*10)}.nc')
    print(CPC_file_path_masked_with_percentages)
    if not os.path.exists(CPC_file_path_with_percentages):
        print(f'Already have masked dataset for {p}th-percentile!')
    else:
        print(f'Making masked dataset for {p}th-percentile!')
        complete_ds = xr.open_dataset(CPC_file_path_with_percentages)
        percentile_ds_masked = complete_ds.where(complete_ds.percentile >= p)
        percentile_ds_masked.to_netcdf(CPC_file_path_masked_with_percentages)
        print(f"Done with {p}!")

test_percentiles = [90, 95, 97.5, 99]
for t in test_percentiles:
    make_masked_dataset(t)