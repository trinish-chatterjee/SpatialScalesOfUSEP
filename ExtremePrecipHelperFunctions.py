import xarray as xr
import numpy as np
import os
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from collections import Counter
import time
from itertools import product
from math import radians, degrees, sin, cos, asin, acos, sqrt
import copy
import sys
import geopandas as gpd
from shapely.geometry import Point
from rasterio import features
from affine import Affine
import pandas as pd

def great_circle(lat1, lon1, lat2, lon2):
    if lat1 == lat2 and lon1 == lon2:
        return 0.0
    else:
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        return 6371.009 * (acos(sin(lat1) * sin(lat2) + cos(lat1) * cos(lat2) * cos(lon1 - lon2)))

def great_circle_vectorized(lat1, lon1, lat2, lon2):
    """
    Compute great-circle distance (in km) between one reference point (lat1, lon1)
    and arrays of other points (lat2, lon2).
    lat2 and lon2 must be NumPy arrays of the same shape.
    """
    # Convert all angles to radians
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    # Great-circle formula (cosine law)
    cos_dist = (
        np.sin(lat1_rad) * np.sin(lat2_rad)
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.cos(lon1_rad - lon2_rad)
    )

    # Numerical safety: clamp values to [-1, 1]
    cos_dist = np.clip(cos_dist, -1, 1)
    
    # Earth's mean radius (km)
    R = 6371.009
    return R * np.arccos(cos_dist)

def haversine(lat1, lon1, lat2, lon2):
    # Haversine formula to calculate distance on a sphere
    R = 6371.0  # Earth radius in kilometers
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = R * c
    return distance

def calculate_gridcell_area(ds):
    """
    Calculate the surface area (km²) of each grid cell in a lat/lon dataset,
    using half-cell distances on both sides to compute Δlat and Δlon.
    Edge cells are left as NaN (no wrap-around).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with 1D coordinates 'lat' and 'lon' (in degrees).

    Returns
    -------
    area_da : xarray.DataArray
        (lat, lon) array giving the gridcell area in km².
    """

    # Extract coordinate values
    lats = ds['lat'].values
    lons = ds['lon'].values

    nlat = len(lats)
    nlon = len(lons)

    # --- Compute delta-lat using half-cell distances ---
    dlat = np.full(nlat, np.nan)
    for i in range(1, nlat - 1):
        dlat[i] = (np.abs(lats[i] - lats[i - 1]) / 2.0) + (np.abs(lats[i + 1] - lats[i]) / 2.0)
    # edges remain NaN

    # --- Compute delta-lon using half-cell distances ---
    dlon = np.full(nlon, np.nan)
    for j in range(1, nlon - 1):
        dlon[j] = (np.abs(lons[j] - lons[j - 1]) / 2.0) + (np.abs(lons[j + 1] - lons[j]) / 2.0)
    
    # edges remain NaN
    # Compute the "edges" of each gridcell in degrees
    lat_n = lats + dlat / 2  # northern edge
    lat_s = lats - dlat / 2  # southern edge
    lon_e = lons + dlon / 2  # eastern edge
    lon_w = lons - dlon / 2  # western edge

    # 2D meshgrids for boundaries
    lat_n2d, lon_e2d = np.meshgrid(lat_n, lon_e, indexing="ij")
    lat_s2d, lon_w2d = np.meshgrid(lat_s, lon_w, indexing="ij")

    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    
    # Compute north–south height of each gridcell
    north_south_km = haversine(
        lat_n[:, None], lon2d,  # lat_n broadcast over lon
        lat_s[:, None], lon2d
    )
    
    # Compute east–west width of each gridcell
    east_west_km = haversine(
        lat2d, lon_w[None, :],  # lon_w broadcast over lat
        lat2d, lon_e[None, :]
    )

    # --- Compute area (approx rectangle) ---
    area = north_south_km * east_west_km

    # Mask out invalid edges
    area[~np.isfinite(area)] = np.nan
    area[area <= 0] = np.nan

    # Return as DataArray
    area_da = xr.DataArray(
        area,
        dims=('lat', 'lon'),
        coords={'lat': ds['lat'], 'lon': ds['lon']},
        name='gridcell_area_km2',
    )

    return area_da

    
def get_area(p, gridspacing):
    lat_distance = haversine(p[0]-gridspacing/2, p[1], p[0]+gridspacing/2, p[1])
    lon_distance = haversine(p[0], p[1]-gridspacing/2, p[0], p[1]+gridspacing/2)
    return lat_distance * lon_distance

# Function to adjust longitude from 0-360 to -180 to 180
def adjust_longitude(lon):
    return ((lon + 180) % 360) - 180

def attach_US_climreg_info(ds, path_to_climate_division_gf):
    # Attach the climate division and climate region to those datasets
    climate_division_gdf = gpd.read_file(path_to_climate_division_gf)
    
    # Define the climate regions
    climate_regions = {
        "Northeast": ["CT", "DE", "ME", "MD", "MA", "NH", "NJ", "NY", "PA", "RI", "VT"],
        "Upper Midwest": ["IA", "MI", "MN", "WI"],
        "Ohio Valley": ["IL", "IN", "KY", "MO", "OH", "TN", "WV"],
        "Southeast": ["AL", "FL", "GA", "NC", "SC", "VA"],
        "Northern Rockies and Plains": ["MT", "NE", "ND", "SD", "WY"],
        "South": ["AR", "KS", "LA", "MS", "OK", "TX"],
        "Southwest": ["AZ", "CO", "NM", "UT"],
        "Northwest": ["ID", "OR", "WA"],
        "West": ["CA", "NV"]
    }
    
    # Map region names to numbers
    region_to_number = {
        "Northeast": 1,
        "Upper Midwest": 2,
        "Ohio Valley": 3,
        "Southeast": 4,
        "Northern Rockies and Plains": 5,
        "South": 6,
        "Southwest": 7,
        "Northwest": 8,
        "West": 9
    }
    
    # Reverse the mapping for quick lookup
    state_to_region = {state: region for region, states in climate_regions.items() for state in states}

    # Function to get the climate division and region for each lat/lon
    def get_climate_info(lat, lon, climate_division_gdf, state_to_region, region_to_number):
        lon_adjusted = adjust_longitude(lon)
        point = Point(lon_adjusted, lat)
        division_info = climate_division_gdf[climate_division_gdf.contains(point)]
        
        if not division_info.empty:
            climdiv = division_info['CLIMDIV'].values[0]
            climdivname = division_info['NAME'].values[0]
            state_abbrv = division_info['ST_ABBRV'].values[0]
            climregname = state_to_region.get(state_abbrv, np.nan)
            climreg = region_to_number.get(climregname, np.nan)
        else:
            climdiv = np.nan
            climdivname = np.nan
            climregname = np.nan
            climreg = np.nan
            
        return climdiv, climdivname, climreg, climregname

    # Create arrays to store the divisions and regions
    climdivs = np.full((ds.sizes['lat'], ds.sizes['lon']), np.nan, dtype=float)
    climdivnames = np.empty((ds.sizes['lat'], ds.sizes['lon']), dtype=object)
    climregs = np.full((ds.sizes['lat'], ds.sizes['lon']), np.nan, dtype=float)
    climregnames = np.empty((ds.sizes['lat'], ds.sizes['lon']), dtype=object)

    # Loop through all lat/lon points and get the corresponding division and region
    for i, lat in enumerate(ds.lat.values):
        if i % 5 == 0:
            print(f"Adding Climdiv Data for lat {lat}...")
        for j, lon in enumerate(ds.lon.values):
            climdiv, climdivname, climreg, climregname = get_climate_info(lat, lon, climate_division_gdf, state_to_region, region_to_number)
            climdivs[i, j] = climdiv
            climdivnames[i, j] = climdivname
            climregs[i, j] = climreg
            climregnames[i, j] = climregname

    # Convert to integers where possible and NaNs elsewhere
    climdivs = np.nan_to_num(climdivs, copy=False).astype(int)
    climdivs = np.where(climdivs == 0, np.nan, climdivs)
    climregs = np.nan_to_num(climregs, copy=False).astype(int)
    climregs = np.where(climregs == 0, np.nan, climregs)

    # Add divisions and regions as new coordinates to the dataset
    ds = ds.assign_coords(climdiv=(('lat', 'lon'), climdivs))
    ds = ds.assign_coords(climdivname=(('lat', 'lon'), climdivnames))
    ds = ds.assign_coords(climreg=(('lat', 'lon'), climregs))
    ds = ds.assign_coords(climregname=(('lat', 'lon'), climregnames))

    return ds


def attach_US_climreg_info_fast(ds, path_to_climate_division_gf):
    """
    Vectorized spatial join: assign CLIMDIV/NAME/ST_ABBRV to every (lat,lon) grid cell,
    then map to climate regions. ~100x faster than per-point loops.
    """
    # ---- load polygons & ensure WGS84 ----
    div_gdf = gpd.read_file(path_to_climate_division_gf)
    if div_gdf.crs is None:
        # assume EPSG:4326 if unspecified; otherwise set to your known CRS
        div_gdf.set_crs(epsg=4326, inplace=True)
    else:
        div_gdf = div_gdf.to_crs(epsg=4326)

    # ---- region mapping ----
    climate_regions = {
        "Northeast": ["CT","DE","ME","MD","MA","NH","NJ","NY","PA","RI","VT"],
        "Upper Midwest": ["IA","MI","MN","WI"],
        "Ohio Valley": ["IL","IN","KY","MO","OH","TN","WV"],
        "Southeast": ["AL","FL","GA","NC","SC","VA"],
        "Northern Rockies and Plains": ["MT","NE","ND","SD","WY"],
        "South": ["AR","KS","LA","MS","OK","TX"],
        "Southwest": ["AZ","CO","NM","UT"],
        "Northwest": ["ID","OR","WA"],
        "West": ["CA","NV"],
    }
    region_to_number = {
        "Northeast": 1, "Upper Midwest": 2, "Ohio Valley": 3, "Southeast": 4,
        "Northern Rockies and Plains": 5, "South": 6, "Southwest": 7,
        "Northwest": 8, "West": 9
    }
    state_to_region = {st: reg for reg, states in climate_regions.items() for st in states}

    # ---- build grid as points (vectorized) ----
    lats = ds["lat"].values
    lons = ds["lon"].values
    # Adjust once
    lons_adj = adjust_longitude(lons)

    # meshgrid with indices so we can reshape later
    JJ, II = np.meshgrid(np.arange(len(lons)), np.arange(len(lats)))   # (lat,lon) index grids
    LON, LAT = np.meshgrid(lons_adj, lats)                             # (lat,lon) coord grids

    pts_df = pd.DataFrame({
        "i": II.ravel(),
        "j": JJ.ravel(),
        "lat": LAT.ravel(),
        "lon": LON.ravel(),
    })
    gpts = gpd.GeoDataFrame(
        pts_df,
        geometry=gpd.points_from_xy(pts_df["lon"], pts_df["lat"]),
        crs="EPSG:4326"
    )

    # ---- spatial join once (uses spatial index) ----
    # predicate can be "within" or "intersects"; "within" is stricter
    joined = gpd.sjoin(gpts, div_gdf[["CLIMDIV","NAME","ST_ABBRV","geometry"]], how="left", predicate="within")

    # ---- map to region + number ----
    joined["climdiv"]     = joined["CLIMDIV"]
    joined["climdivname"] = joined["NAME"]
    joined["climregname"] = joined["ST_ABBRV"].map(state_to_region)
    joined["climreg"]     = joined["climregname"].map(region_to_number).astype("float")

    # ---- reshape back to (lat,lon) arrays ----
    nlat = len(lats); nlon = len(lons)
    def back(arr):
        out = np.full((nlat, nlon), np.nan, dtype=object if arr.dtype==object else float)
        out[joined["i"], joined["j"]] = arr
        return out

    climdiv      = back(joined["climdiv"].to_numpy(dtype=float))
    climdivname  = back(joined["climdivname"].to_numpy(object))
    climreg      = back(joined["climreg"].to_numpy(float))
    climregname  = back(joined["climregname"].to_numpy(object))

    # ints with NaN -> keep float for NaN support
    # (optional) cast to int with masked arrays if you prefer integers
    # attach as coords
    ds = ds.assign_coords(
        climdiv      = (("lat","lon"), climdiv),
        climdivname  = (("lat","lon"), climdivname),
        climreg      = (("lat","lon"), climreg),
        climregname  = (("lat","lon"), climregname),
    )
    return ds

def attach_custom_regions_fast(ds, path_to_region_file):
    """
    Vectorized spatial join: assign custom REGION_ID and NAME
    to every (lat,lon) grid cell using a user-defined GeoJSON/shapefile.
    """

    # ---- load polygons ----
    region_gdf = gpd.read_file(path_to_region_file)

    # Ensure WGS84
    if region_gdf.crs is None:
        region_gdf.set_crs(epsg=4326, inplace=True)
    else:
        region_gdf = region_gdf.to_crs(epsg=4326)

    # Ensure required columns exist
    required_cols = ["REGION_ID", "NAME"]
    for col in required_cols:
        if col not in region_gdf.columns:
            raise ValueError(f"Region file must contain column '{col}'")

    # ---- build grid as points ----
    lats = ds["lat"].values
    lons = ds["lon"].values
    lons_adj = adjust_longitude(lons)

    nlat = len(lats)
    nlon = len(lons)

    JJ, II = np.meshgrid(np.arange(nlon), np.arange(nlat))
    LON, LAT = np.meshgrid(lons_adj, lats)

    pts_df = pd.DataFrame({
        "i": II.ravel(),
        "j": JJ.ravel(),
        "lat": LAT.ravel(),
        "lon": LON.ravel(),
    })

    gpts = gpd.GeoDataFrame(
        pts_df,
        geometry=gpd.points_from_xy(pts_df["lon"], pts_df["lat"]),
        crs="EPSG:4326"
    )

    # ---- spatial join ----
    joined = gpd.sjoin(
        gpts,
        region_gdf[["REGION_ID", "NAME", "geometry"]],
        how="left",
        predicate="intersects"
    )

    # Guard against overlapping polygons
    if joined.duplicated(subset=["i", "j"]).any():
        raise ValueError("Overlapping region polygons detected. Grid cell assigned to multiple regions.")

    # ---- reshape back to (lat,lon) ----
    def back(arr, dtype=float):
        out = np.full((nlat, nlon), np.nan, dtype=dtype)
        out[joined["i"], joined["j"]] = arr
        return out

    climreg = back(joined["REGION_ID"].to_numpy(dtype=float), dtype=float)
    climregname = back(joined["NAME"].to_numpy(object), dtype=object)

    # ---- attach as coordinates ----
    ds = ds.assign_coords(
        climreg     = (("lat","lon"), climreg),
        climregname = (("lat","lon"), climregname),
    )

    return ds


def attach_US_climreg_info_rasterize(ds, path_to_climate_division_gf):
    div_gdf = gpd.read_file(path_to_climate_division_gf)
    if div_gdf.crs is None:
        div_gdf.set_crs(epsg=4326, inplace=True)
    else:
        div_gdf = div_gdf.to_crs(epsg=4326)

    # grid
    lats = ds["lat"].values
    lons = ds["lon"].values
    lons_adj = ((lons + 180) % 360) - 180

    nlat, nlon = len(lats), len(lons_adj)
    # build affine transform for rasterization: from pixel to lon/lat
    # Note: rasterio assumes origin at top-left; make sure lat is descending
    if np.all(np.diff(lats) < 0):
        lat_desc = lats
    else:
        lat_desc = lats[::-1]  # flip if ascending
    dy = np.abs(np.diff(lat_desc).mean())
    dx = np.abs(np.diff(lons_adj).mean())
    transform = Affine.translation(lons_adj.min() - dx/2, lat_desc.max() + dy/2) * Affine.scale(dx, -dy)

    # numeric codes (avoid strings for speed)
    # Map each polygon to an integer climdiv code; keep lookup tables for names/regions
    div_gdf = div_gdf.copy()
    div_gdf["CLIMDIV_INT"] = pd.factorize(div_gdf["CLIMDIV"])[0] + 1  # 1..K, 0 reserved for nodata

    shapes = list(zip(div_gdf.geometry, div_gdf["CLIMDIV_INT"]))

    # rasterize climdiv int id
    raster = features.rasterize(
        shapes,
        out_shape=(nlat, nlon) if np.all(np.diff(lats) < 0) else (nlat, nlon),  # same shape
        transform=transform,
        fill=0,
        dtype="int32"
    )
    # If we flipped lat, unflip back
    if not np.all(np.diff(lats) < 0):
        raster = raster[::-1, :]

    # lookups
    int_to_climdiv = dict(zip(div_gdf["CLIMDIV_INT"], div_gdf["CLIMDIV"]))
    int_to_name    = dict(zip(div_gdf["CLIMDIV_INT"], div_gdf["NAME"]))
    int_to_state   = dict(zip(div_gdf["CLIMDIV_INT"], div_gdf["ST_ABBRV"]))

    # region mapping
    climate_regions = {
        "Northeast": ["CT","DE","ME","MD","MA","NH","NJ","NY","PA","RI","VT"],
        "Upper Midwest": ["IA","MI","MN","WI"],
        "Ohio Valley": ["IL","IN","KY","MO","OH","TN","WV"],
        "Southeast": ["AL","FL","GA","NC","SC","VA"],
        "Northern Rockies and Plains": ["MT","NE","ND","SD","WY"],
        "South": ["AR","KS","LA","MS","OK","TX"],
        "Southwest": ["AZ","CO","NM","UT"],
        "Northwest": ["ID","OR","WA"],
        "West": ["CA","NV"],
    }
    region_to_number = {
        "Northeast": 1, "Upper Midwest": 2, "Ohio Valley": 3, "Southeast": 4,
        "Northern Rockies and Plains": 5, "South": 6, "Southwest": 7,
        "Northwest": 8, "West": 9
    }
    state_to_region = {st: reg for reg, states in climate_regions.items() for st in states}

    # build outputs
    climdiv_int = raster.astype("float32")
    climdiv     = np.full_like(climdiv_int, np.nan, dtype="float32")
    climdivname = np.empty(raster.shape, dtype=object)
    climreg     = np.full_like(climdiv_int, np.nan, dtype="float32")
    climregname = np.empty(raster.shape, dtype=object)

    mask = raster > 0
    idxs = raster[mask]
    # vectorized fill using np.take with lists built in same order
    # (for clarity, use loops over masked indices; still fast)
    flat = np.flatnonzero(mask)
    for k, flat_idx in enumerate(flat):
        i, j = np.unravel_index(flat_idx, raster.shape)
        cid_int = raster[i, j]
        state = int_to_state.get(cid_int)
        regname = state_to_region.get(state, None)
        climdiv[i, j]     = int_to_climdiv.get(cid_int, np.nan) if isinstance(int_to_climdiv.get(cid_int, None), (int,float)) else np.nan
        climdivname[i, j] = int_to_name.get(cid_int, None)
        climreg[i, j]     = region_to_number.get(regname, np.nan)
        climregname[i, j] = regname

    ds = ds.assign_coords(
        climdiv      = (("lat","lon"), climdiv),
        climdivname  = (("lat","lon"), climdivname),
        climreg      = (("lat","lon"), climreg),
        climregname  = (("lat","lon"), climregname),
    )
    return ds


def attach_US_climreg_info_stations(ds, path_to_climate_division_gf):
    """Attaches climate division and climate region information to a station-based dataset."""
    # Load climate division shapefile
    climate_division_gdf = gpd.read_file(path_to_climate_division_gf)
    
    # Define the climate regions
    climate_regions = {
        "Northeast": ["CT", "DE", "ME", "MD", "MA", "NH", "NJ", "NY", "PA", "RI", "VT"],
        "Upper Midwest": ["IA", "MI", "MN", "WI"],
        "Ohio Valley": ["IL", "IN", "KY", "MO", "OH", "TN", "WV"],
        "Southeast": ["AL", "FL", "GA", "NC", "SC", "VA"],
        "Northern Rockies and Plains": ["MT", "NE", "ND", "SD", "WY"],
        "South": ["AR", "KS", "LA", "MS", "OK", "TX"],
        "Southwest": ["AZ", "CO", "NM", "UT"],
        "Northwest": ["ID", "OR", "WA"],
        "West": ["CA", "NV"]
    }
    
    # Map region names to numbers
    region_to_number = {region: i+1 for i, region in enumerate(climate_regions.keys())}
    
    # Reverse the mapping for quick lookup
    state_to_region = {state: region for region, states in climate_regions.items() for state in states}

    # Function to get the climate division and region for each station
    def get_climate_info(lat, lon, climate_division_gdf, state_to_region, region_to_number):
        point = Point(lon, lat)
        division_info = climate_division_gdf[climate_division_gdf.contains(point)]
        
        if not division_info.empty:
            climdiv = division_info['CLIMDIV'].values[0]
            climdivname = division_info['NAME'].values[0]
            state_abbrv = division_info['ST_ABBRV'].values[0]
            climregname = state_to_region.get(state_abbrv, np.nan)
            climreg = region_to_number.get(climregname, np.nan)
        else:
            climdiv = np.nan
            climdivname = np.nan
            climregname = np.nan
            climreg = np.nan
        
        return climdiv, climdivname, climreg, climregname

    # Prepare arrays to store results
    num_stations = ds.dims['STATION']
    climdivs = np.full(num_stations, np.nan, dtype=float)
    climdivnames = np.empty(num_stations, dtype=object)
    climregs = np.full(num_stations, np.nan, dtype=float)
    climregnames = np.empty(num_stations, dtype=object)

    total_stations = len(ds.LATITUDE.values)
    # Loop through all stations and assign climate info
    for i, (lat, lon) in enumerate(zip(ds.LATITUDE.values, ds.LONGITUDE.values)):
        if i % 500 == 0:
            print(f"Adding Climdiv Data for {i} out of {total_stations}...")

        climdiv, climdivname, climreg, climregname = get_climate_info(lat, lon, climate_division_gdf, state_to_region, region_to_number)
        climdivs[i] = climdiv
        climdivnames[i] = climdivname
        climregs[i] = climreg
        climregnames[i] = climregname

    # Convert to xarray DataArray and assign to dataset
    ds = ds.assign_coords(climdiv=("STATION", climdivs))
    ds = ds.assign_coords(climdivname=("STATION", climdivnames))
    ds = ds.assign_coords(climreg=("STATION", climregs))
    ds = ds.assign_coords(climregname=("STATION", climregnames))
    
    return ds
    
def attach_CSA_data(ds, shapefile_path):
    # Attach the climate division and climate region to those datasets
    climate_division_gdf = gpd.read_file(shapefile_path)
    
    # Function to get the climate division and region for each lat/lon
    def get_climate_info(lat, lon, climate_division_gdf):
        lon_adjusted = adjust_longitude(lon)
        point = Point(lon_adjusted, lat)
        division_info = climate_division_gdf[climate_division_gdf.contains(point)]
        
        if not division_info.empty:
            csafp = division_info['CSAFP'].values[0]
            csa_name = division_info['NAME'].values[0]
        else:
            csafp = np.nan
            csa_name = np.nan
        
        return csafp, csa_name

    # Create arrays to store the divisions and regions
    csafps = np.full((ds.sizes['lat'], ds.sizes['lon']), np.nan, dtype=float)
    csa_names = np.empty((ds.sizes['lat'], ds.sizes['lon']), dtype=object)

    # Loop through all lat/lon points and get the corresponding division and region
    for i, lat in enumerate(ds.lat.values):
        if i % 5 == 0:
            print(f"Adding Climdiv Data for lat {lat}...")
        for j, lon in enumerate(ds.lon.values):
            csafp, csa_name = get_climate_info(lat, lon, climate_division_gdf)
            csafps[i, j] = csafp
            csa_names[i, j] = csa_name            


    # Convert to integers where possible and NaNs elsewhere
    csafp = np.nan_to_num(csafp, copy=False).astype(int)

    # Add divisions and regions as new coordinates to the dataset
    ds = ds.assign_coords(csafp=(('lat', 'lon'), csafps))
    ds = ds.assign_coords(csa_name=(('lat', 'lon'), csa_names))

    return ds

def attach_county_level_data(ds, shapefile_path):
    # Attach the climate division and climate region to those datasets
    climate_division_gdf = gpd.read_file(shapefile_path)
    
    # Function to get the climate division and region for each lat/lon
    def get_climate_info(lat, lon, climate_division_gdf):
        lon_adjusted = adjust_longitude(lon)
        point = Point(lon_adjusted, lat)
        division_info = climate_division_gdf[climate_division_gdf.contains(point)]
        if not division_info.empty:
            county_geoid = division_info['GEOID'].values[0]
            county_name = division_info['NAME'].values[0]
        else:
            county_geoid = np.nan
            county_name = np.nan
        
        return county_geoid, county_name

    # Create arrays to store the divisions and regions
    county_geoids = np.full((ds.sizes['lat'], ds.sizes['lon']), np.nan, dtype=float)
    county_names = np.empty((ds.sizes['lat'], ds.sizes['lon']), dtype=object)

    # Loop through all lat/lon points and get the corresponding division and region
    for i, lat in enumerate(ds.lat.values):
        if i % 5 == 0:
            print(f"Adding County Data for lat {lat}...")
        for j, lon in enumerate(ds.lon.values):
            county_geoid, county_name = get_climate_info(lat, lon, climate_division_gdf)
            county_geoids[i, j] = county_geoid
            county_names[i, j] = county_name            


    # Convert to integers where possible and NaNs elsewhere
    county_geoids = np.nan_to_num(county_geoids, copy=False).astype(int)

    # Add divisions and regions as new coordinates to the dataset
    ds = ds.assign_coords(county_geoid=(('lat', 'lon'), county_geoids))
    ds = ds.assign_coords(county_name=(('lat', 'lon'), county_names))

    return ds