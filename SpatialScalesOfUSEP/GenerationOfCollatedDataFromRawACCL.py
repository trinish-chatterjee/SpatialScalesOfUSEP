from collections import deque
import importlib
import numpy as np
import os
import sys 
import tqdm
import xarray as xr
if __name__ == "__main__":
    ExtremePrecipHelperFunctions = importlib.import_module('ExtremePrecipHelperFunctions')
    # -----------------------------
    # Generate Reference Grid for CPC Unified
    # -----------------------------
    input_dir = "CPCUnified"
    print("Generating Reference Grid for CPC Unified...") 
    cpc_1day_climinfo = xr.open_dataset(os.path.join(input_dir, f'CPC_Unified_1980-2025_with_climinfo.nc'))
    
    regions = np.unique(cpc_1day_climinfo.climreg.data)[:-1]
    region_names = ["Northeast", "Upper Midwest", "Ohio Valley", 
                    "Southeast", "Northern Rockies and Plains", "South", 
                    "Southwest", "Northwest", "West"]
    climreg_codes = cpc_1day_climinfo.climreg.values.flatten()
    climreg_names = cpc_1day_climinfo.climregname.values.flatten()
    valid_mask = ~np.isnan(climreg_codes)
    climreg_codes = climreg_codes[valid_mask].astype(int)
    climreg_names = climreg_names[valid_mask]
    climreg_dict = dict(zip(climreg_codes, climreg_names))
    
    climreg_reference_grid = cpc_1day_climinfo.climreg
    area_da = ExtremePrecipHelperFunctions.calculate_gridcell_area(cpc_1day_climinfo)
    climreg_reference_grid = climreg_reference_grid.assign_coords(gridcell_area_km2=area_da)

    def fill_climreg_bfs(climreg_da):
        """
        Fills NaN values in climreg DataArray with nearest valid region labels
        using a breadth-first search from each NaN cell.
    
        Parameters:
            climreg_da (xr.DataArray): 2D DataArray with shape (lat, lon) and some NaN values
    
        Returns:
            xr.DataArray: Same shape as input, with NaNs filled by nearest label
        """
        filled = climreg_da.copy().values
        nlat, nlon = filled.shape
    
        # Track which cells we've visited
        visited = np.full_like(filled, False, dtype=bool)
    
        # Initialize queue with all valid (non-NaN) cells
        queue = deque()
        for i in range(nlat):
            for j in range(nlon):
                if not np.isnan(filled[i, j]):
                    queue.append((i, j))
                    visited[i, j] = True
    
        # Define 4-connected neighbors (up, down, left, right)
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
        # Perform BFS
        while queue:
            i, j = queue.popleft()
            for di, dj in neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < nlat and 0 <= nj < nlon and not visited[ni, nj]:
                    # Fill NaN with current region label
                    if np.isnan(filled[ni, nj]):
                        filled[ni, nj] = filled[i, j]
                    visited[ni, nj] = True
                    queue.append((ni, nj))
    
        # Return filled DataArray with same coords and dims
        return xr.DataArray(
            filled,
            coords=climreg_da.coords,
            dims=climreg_da.dims,
            name=f"{climreg_da.name}_filled"
        )
    climreg_extended = fill_climreg_bfs(climreg_reference_grid['climreg'])
    
    climreg_extended_da = xr.DataArray(
        data=climreg_extended,
        coords={'lat': climreg_reference_grid['lat'].values, 'lon': climreg_reference_grid['lon'].values},
        dims=('lat', 'lon'),
        name='climreg_extended'
    )
    
    climreg_reference_grid = climreg_reference_grid.assign_coords(climreg_extended=climreg_extended_da)
    print("Done Generating Reference Grid for CPC Unified!") 

# -----------------------------
# Generate Collated Data By Climate Region
# -----------------------------
def process_dataset_by_label(
    ds_key,
    ds,
    region_names,
    regions,
    climreg_reference_grid,
    input_dir
):
    """
    Process one dataset 'ds' identified by ds_key.
    Computes per‐label statistics by region and writes out netCDF files.
    """
    organized_data_all = {}
    # Pre‐extract arrays for speed
    labels_all = ds.labels.values         # assume ds has variable 'labels'
    areas_all = ds.areas.values           # same shape as labels
    precip_all = ds.precip.values         # same shape
    avgpct_all = ds.avg_percentile.values # or ds.avg_percentile

    climreg_all = climreg_reference_grid.climreg_extended.values
    cellarea_all = climreg_reference_grid.gridcell_area_km2.values

    # Storage structure
    storage = {
        reg: {
            "labels": [], "areas": [], "areas_in_climreg": [],
            "avg_percentile": [], "dates": [],
            "gridcellcount": [], "p99": []
        }
        for reg in regions
    }

    times = ds.time.values
    nt, nlat, nlon = labels_all.shape

    for d in tqdm.tqdm(range(nt), desc=f"Processing {ds_key}", unit="day"):
        day_labels = labels_all[d]
        day_areas = areas_all[d]
        day_avgpct = avgpct_all[d]
        date = times[d]

        # identify active cluster labels (exclude NaN)
        unique = np.unique(day_labels[~np.isnan(day_labels)])
        # remove possible background label 0 if any
        unique = unique[unique != 0]

        if unique.size == 0:
            # no clusters this day
            continue

        for lbl in unique:
            mask = day_labels == lbl
            gridcellcount = np.count_nonzero(mask)
            if gridcellcount == 0:
                continue

            # area and avg_percentile of the cluster (assuming all member‐cells have the same area field in 'areas')
            area = np.nanmax(day_areas[mask])

            avg_percentile = np.nanmax(day_avgpct[mask])

            # find which climregs are touched
            climregs = np.unique(climreg_all[mask])
            climregs = climregs[~np.isnan(climregs)]

            for cr in climregs:
                reg = cr  
                # compute area within this climreg
                submask = mask & (climreg_all == cr)
                total_area_in_cr = np.nansum(cellarea_all[submask])

                # Append results
                storage[reg]["labels"].append(int(lbl))
                storage[reg]["areas"].append(float(area))
                storage[reg]["areas_in_climreg"].append(float(total_area_in_cr))
                storage[reg]["avg_percentile"].append(float(avg_percentile))
                storage[reg]["dates"].append(np.datetime64(date))
                storage[reg]["gridcellcount"].append(int(gridcellcount))

    # After loop: write out per‐region files
    for i, reg in enumerate(regions):
        s = storage[reg]
        if len(s["labels"]) == 0:
            print(f"Skipping region {reg} — no data")
            continue

        out = xr.Dataset(
            data_vars={
                "areas": ("labels", s["areas"]),
                "areas_in_climreg": ("labels", s["areas_in_climreg"]),
                "avg_percentile": ("labels", s["avg_percentile"]),
                "dates": ("labels", s["dates"]),
                "gridcellcount": ("labels", s["gridcellcount"]),
            },
            coords={"labels": ("labels", s["labels"])},
        )

        if __name__ == "__main__":
            fname = os.path.join(input_dir, f"{ds_key}_{region_names[i]}_ACCL_data_by_label.nc4")
            out.to_netcdf(fname)
            print(f"Saved {fname}")
        else:
            organized_data_all[reg] = out
    if not __name__ == "__main__":
        return organized_data_all
  

# -----------------------------
# Import Data
# -----------------------------
if __name__ == "__main__":
    test_percentiles = [90, 95, 97.5, 99]
    datasets = {}
    for i,t in enumerate(test_percentiles, start = 1):
        ds_key = f"CPC_Unified_1980-2024_Raw_ACCL_p{int(t*10)}"
        print(f"[{i}/{len(test_percentiles)}] Processing dataset: {ds_key}")
        ds = xr.open_dataset(os.path.join(input_dir, f'CPC_Unified_1980-2024_Raw_ACCL_p{int(t*10)}.nc'))
        
        process_dataset_by_label(ds_key, 
                                 ds,
                                 region_names,
                                 regions,
                                 climreg_reference_grid,
                                 input_dir)
        print(f"Finished {ds_key}")
            
    print("All datasets processed.")

