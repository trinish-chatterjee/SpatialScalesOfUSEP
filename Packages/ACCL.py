from collections import deque
from ExtremePrecipHelperFunctions import calculate_gridcell_area, great_circle_vectorized, get_area
import numpy as np
from scipy import ndimage
from sklearn.neighbors import BallTree
from sklearn.cluster import DBSCAN
import tqdm
import xarray as xr

def get_connected_clusters_on_day_balltree(day_mask, max_distance_km, lats, lons, cluster_start, gridcell_area_np):
    """
    Cluster all 1-valued cells in day_mask into connected groups,
    where 'connected' means within max_distance_km (great-circle distance).
    Uses BallTree + BFS.
    """
    # Find coordinates of '1' points
    points_idx = np.argwhere(day_mask == 1)
    if points_idx.size == 0:
        return np.full_like(day_mask, np.nan), np.full_like(day_mask, np.nan), {}

    lat_vals = lats[points_idx[:, 0]]
    lon_vals = lons[points_idx[:, 1]]
    coords = np.vstack([lat_vals, lon_vals]).T  # shape (N, 2)
    coords_rad = np.radians(coords)

    # Build BallTree (great-circle)
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = max_distance_km / 6371.0

    # Adjacency list: each element is an array of indices of neighbors
    neighbors = tree.query_radius(coords_rad, r=radius_rad)
    
    n_points = len(coords)
    visited = np.zeros(n_points, dtype=bool)
    labels_flat = np.full(n_points, np.nan)
    cluster_areas = {}
    current_label = cluster_start
    cell_areas = gridcell_area_np[points_idx[:, 0], points_idx[:, 1]]
    # BFS clustering
    for i in range(n_points):
        if visited[i]:
            continue

        queue = deque([i])
        visited[i] = True
        cluster_indices = []

        while queue:
            idx = queue.popleft()
            cluster_indices.append(idx)
            for nbr in neighbors[idx]:
                if not visited[nbr]:
                    visited[nbr] = True
                    queue.append(nbr)

        # Assign cluster label and compute total area by summing individual cell areas
        labels_flat[cluster_indices] = current_label

        cluster_areas[current_label] = np.sum(cell_areas[cluster_indices])
        current_label += 1

    # Map 1D cluster labels back to 2D grid
    labels_2d = np.full_like(day_mask, np.nan)
    labels_2d[points_idx[:, 0], points_idx[:, 1]] = labels_flat

    # Area map: each cell gets its cluster's total area
    areas_2d = np.full_like(day_mask, np.nan, dtype=float)
    for lbl, area_val in cluster_areas.items():
        areas_2d[labels_2d == lbl] = area_val

    return labels_2d, areas_2d, cluster_areas

def get_connected_clusters_on_day_dbscan(day_mask, max_distance_km, lats, lons, cluster_start, gridcell_area_np):
    """
    Cluster all 1-valued cells in day_mask into connected groups using DBSCAN.
    Points within max_distance_km (great-circle distance) are considered connected.
    Uses haversine distance for true spherical geometry.
    """
    # Find indices of non-NaN cells (cells == 1)
    points_idx = np.argwhere(day_mask == 1)
    if points_idx.size == 0:
        return np.full_like(day_mask, np.nan), np.full_like(day_mask, np.nan), {}

    lat_vals = lats[points_idx[:, 0]]
    lon_vals = lons[points_idx[:, 1]]
    coords = np.vstack([lat_vals, lon_vals]).T  # shape (N, 2)
    coords_rad = np.radians(coords)

    # --- DBSCAN clustering ---
    radius_rad = max_distance_km / 6371.0
    db = DBSCAN(eps=radius_rad, min_samples=1, metric="haversine", algorithm="ball_tree")
    cluster_labels = db.fit_predict(coords_rad)
    #print(cluster_labels)

    # Adjust cluster numbering to match your scheme
    unique_labels = np.unique(cluster_labels)
    cluster_map = {lbl: cluster_start + i for i, lbl in enumerate(unique_labels)}
    relabeled = np.vectorize(cluster_map.get)(cluster_labels)
    
    # Compute per-cluster area totals
    cell_areas = gridcell_area_np[points_idx[:, 0], points_idx[:, 1]]

    cluster_areas = {
        new_lbl: float(np.sum(cell_areas[relabeled == new_lbl])) for new_lbl in np.unique(relabeled)
    }

    # Map 1D labels back to 2D grid
    labels_2d = np.full_like(day_mask, np.nan)
    labels_2d[points_idx[:, 0], points_idx[:, 1]] = relabeled

    # Area map: each cell gets its cluster's total area
    areas_2d = np.full_like(day_mask, np.nan, dtype=float)
    for lbl, area_val in cluster_areas.items():
        areas_2d[labels_2d == lbl] = area_val

    return labels_2d, areas_2d, cluster_areas


def run_ACCL(ds, max_distance, cluster_start = 2, drop_extra_vals = False, temps = None, mfc = None):
    print("Calculating Gridcell Area...")
    gridcell_area_np = calculate_gridcell_area(ds).values
    print("Done! Starting Up...")
    clusters = xr.full_like(ds, np.nan)
    clusters_np = clusters.precip.values
    areas_np = clusters_np.copy()
    if not drop_extra_vals:
        avg_percentile_np = clusters_np.copy()

    lats = ds.lat.data
    lons = ds.lon.data
    dates = ds.time.data
    data_np = ds.precip.values
    percentiles_np = ds.percentile.values

    cluster_areas = {}
    
    for d, date in enumerate(tqdm.tqdm(dates, desc=f"Processing Dataset", unit="day")):
        day_of_precip = data_np[d,:,:]
        day_of_percentile = percentiles_np[d,:,:]

        mask = (day_of_precip != 0) & (~np.isnan(day_of_precip))
        day_of_masked = np.where(mask, 1, np.nan)
        
        if not drop_extra_vals:
            day_of_avg_percentile = day_of_masked.copy()
        clustered_data, areas, day_of_cluster_areas = get_connected_clusters_on_day_dbscan(day_of_masked, max_distance, lats, lons, cluster_start, gridcell_area_np)
        cluster_areas.update(day_of_cluster_areas)
        if not np.all(np.isnan(clustered_data)):
            max_cluster = np.nanmax(clustered_data)
            cluster_start = int(max_cluster) + 1
        clusters_np[d,:,:] = clustered_data
        areas_np[d,:,:] = areas
        labels_today = np.unique(clustered_data)[:-1]

        if labels_today.size != 0 and not drop_extra_vals:            
            avg_percentile_per_label = ndimage.mean(day_of_percentile, labels=clustered_data, index=labels_today)

            # preallocate outputs
            day_of_avg_percentile = np.full_like(day_of_percentile, np.nan, dtype=float)
        
            # assign each cluster's max/avg to its member pixels
            for i, label in enumerate(labels_today):
                mask = clustered_data == label
                day_of_avg_percentile[mask] = avg_percentile_per_label[i]

            avg_percentile_np[d,:,:] = day_of_avg_percentile
            
        """
        if d % 100 == 0:
            print('\tDIST:', max_distance, '\t', date, '\t', len(list(cluster_areas.keys())))
            clusters['labels'] = (('time', 'lat', 'lon'), clusters_np)
            
            day_of_dataset_for_debugging = xr.Dataset(
                {
                    'labels': (['lat', 'lon'], clustered_data),
                    'areas': (['lat', 'lon'], areas),
                },
                coords={'lat': lats, 'lon': lons}
            )
            #PrecipFigures.show_basic_USmap(day_of_dataset_for_debugging.labels, date, 'Label')
            PrecipFigures.show_basic_USmap(day_of_dataset_for_debugging.areas, date, 'Area Scale (km^2)')
        """
    clusters['labels'] = (('time', 'lat', 'lon'), clusters_np)
    clusters['areas'] = (('time', 'lat', 'lon'), areas_np)
    if not drop_extra_vals:
        clusters['precip'] = (('time', 'lat', 'lon'), data_np)
        clusters['avg_percentile'] = (('time', 'lat', 'lon'), avg_percentile_np)

    return clusters, cluster_areas       
