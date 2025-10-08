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

from ExtremePrecipHelperFunctions import haversine, great_circle, get_area

sys.path.insert(1, '../../Packages')
import importlib
PrecipFigures = importlib.import_module('PrecipFigures')

def convert_lat_lon_to_index(point, lats, lons):
    lats_in_radius = np.where(lats[:, None] == point[0])[0]  
    lons_in_radius = np.where(lons[:, None] == point[1])[0] 
    print(lats_in_radius, lons_in_radius)
    return (lats_in_radius, lons_in_radius)
    
# Function which will generate a list of lat,lon tuples 
# within the a certain distance of a desired point along 
# with their corresponding distances
# Distance in km
def get_points_within_radius(point, list_of_gridboxes, distance, get_minimum = False, grid_spacing = 0.25):
    list_of_distances = []
    list_of_points_within_radius = []
    for l in list_of_gridboxes:
        dist = great_circle(point[0], point[1], l[0], l[1])
        if dist < distance:
            list_of_distances.append(dist)
            list_of_points_within_radius.append(l)
    if get_minimum and len(list_of_points_within_radius) < 9:
        for lat in [point[0] - grid_spacing, point[0], point[0] + grid_spacing]:
            for lon in [point[1] - grid_spacing, point[1], point[1] + grid_spacing]:
                adjacent_point = (lat, lon)
                if adjacent_point not in list_of_points_within_radius and adjacent_point in list_of_gridboxes:
                    dist = great_circle(point[0], point[1], lat, lon)
                    list_of_points_within_radius.append(adjacent_point)
                    list_of_distances.append(dist)
    return list_of_points_within_radius, list_of_distances

def get_connected_clusters_on_day(day_of, max_distance, grid_spacing, lats, lons, cluster_start):
    current_label = cluster_start
    labels = day_of.copy()
    
    # Start with all points in queue 
    points_with_extremes = np.squeeze(np.where(day_of == 1)).T
    if len(np.shape(points_with_extremes)) == 1:
        points_with_extremes = [points_with_extremes]
    """
    print(lats)
    print(lons)
    print(points_with_extremes)
    print(len(lats))
    print(len(lons))
    print(len(points_with_extremes))
    """
    points_with_extremes = [(lats[p[0]], lons[p[1]]) for p in points_with_extremes] # Turn into Tuples
    # print("TOTAL EXTREME POINTS:", len(points_with_extremes))
    cluster_count = 0
    total_count = 0
    cluster_areas = {}
    while len(points_with_extremes) != 0:
        cluster_areas[current_label] = 0
        starting_point = points_with_extremes[0]
        queue = [starting_point]
        while len(queue) != 0:
            current_point = queue[0]
            list_of_points_within_radius, _ = get_points_within_radius(current_point, 
                                                                       points_with_extremes, 
                                                                       max_distance, 
                                                                       grid_spacing = grid_spacing,
                                                                       get_minimum = True)
            for p in list_of_points_within_radius:
                p_index_lat = np.where(lats == p[0])[0][0]
                p_index_lon = np.where(lons == p[1])[0][0]
                value = day_of[p_index_lat][p_index_lon]
                if value == 1:
                    if p in points_with_extremes:
                        labels[p_index_lat][p_index_lon] = current_label
                        cluster_areas[current_label] += get_area(p, 0.25)
                        points_with_extremes.remove(p)
                        cluster_count +=1
                        if p not in queue:
                            queue.append(p)
            queue = queue[1:]
        # print(current_label, cluster_count)
        total_count += cluster_count
        cluster_count = 0
        current_label += 1
    # print("TOTAL POINTS LABELLED:", total_count)
    areas = labels.copy()
    for k, v in cluster_areas.items():
        areas[areas == k] = v 
    return labels, areas, cluster_areas

def run_ACCL(ds, max_distance, cluster_start = 2, drop_extra_vals = False, temps = None, mfc = None):
    clusters = xr.full_like(ds, np.nan)
    clusters_np = clusters.precip.values
    areas_np = clusters_np.copy()
    precip_np = clusters_np.copy()
    if not drop_extra_vals:
        #max_precip_np = clusters_np.copy()
        #avg_precip_np = clusters_np.copy()
        #tot_precip_np = clusters_np.copy()
        max_percentile_np = clusters_np.copy()
        avg_percentile_np = clusters_np.copy()

    lats = ds.lat.data
    lons = ds.lon.data
    dates = ds.time.data
    data_np = ds.precip.values
    percentiles_np = ds.percentile.values
    #cluster_start = 2
    cluster_areas = {}
    for d, date in enumerate(dates):
        day_of_precip = data_np[d,:,:]
        day_of_percentile = percentiles_np[d,:,:]

        mask = (day_of_precip != 0) & (~np.isnan(day_of_precip))
        day_of_masked = day_of_precip.copy()
        day_of_masked[mask] = 1
        day_of_masked[~mask] = np.nan
        
        if not drop_extra_vals:
            #day_of_max_precip = day_of_masked.copy()
            #day_of_avg_precip = day_of_masked.copy()
            #day_of_tot_precip = day_of_masked.copy()
            day_of_max_percentile = day_of_masked.copy()
            day_of_avg_percentile = day_of_masked.copy()

        clustered_data, areas, day_of_cluster_areas = get_connected_clusters_on_day(day_of_masked, max_distance, 0.25, lats, lons, cluster_start)
        cluster_areas.update(day_of_cluster_areas)
        max_cluster = np.nanmax(clustered_data)
        if not np.isnan(max_cluster):
            cluster_start = int(max_cluster) + 1
        clusters_np[d,:,:] = clustered_data
        areas_np[d,:,:] = areas
        labels_today = np.unique(clustered_data)[:-1]
        if labels_today.size != 0:
            for label in labels_today:
                precip_data_for_label = np.where(clustered_data == label, day_of_precip, np.nan)
                percentile_data_for_label = np.where(clustered_data == label, day_of_percentile, np.nan)

                if not drop_extra_vals:
                    #max_precip = np.nanmax(precip_data_for_label)
                    #avg_precip = np.nanmean(precip_data_for_label)
                    #tot_precip = np.nansum(precip_data_for_label)
                    max_percentile = np.nanmax(percentile_data_for_label)
                    avg_percentile = np.nanmean(percentile_data_for_label)
                    
                    #day_of_max_precip = np.where(clustered_data == label, max_precip, day_of_max_precip)
                    #day_of_avg_precip = np.where(clustered_data == label, avg_precip, day_of_avg_precip)
                    #day_of_tot_precip = np.where(clustered_data == label, tot_precip, day_of_tot_precip)
                    day_of_max_percentile = np.where(clustered_data == label, max_percentile, day_of_max_percentile)
                    day_of_avg_percentile = np.where(clustered_data == label, avg_percentile, day_of_avg_percentile)

        if not drop_extra_vals:
            #max_precip_np[d,:,:] = day_of_max_precip
            #avg_precip_np[d,:,:] = day_of_avg_precip
            #tot_precip_np[d,:,:] = day_of_tot_precip
            max_percentile_np[d,:,:] = day_of_max_percentile
            avg_percentile_np[d,:,:] = day_of_avg_percentile

        if d % 100 == 0:
            print('\tDIST:', max_distance, '\t', date, '\t', len(list(cluster_areas.keys())))
            clusters['labels'] = (('time', 'lat', 'lon'), clusters_np)
            """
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
        #clusters['max_precip'] = (('time', 'lat', 'lon'), max_precip_np)
        #clusters['avg_precip'] = (('time', 'lat', 'lon'), avg_precip_np)
        #clusters['tot_precip'] = (('time', 'lat', 'lon'), tot_precip_np)
        clusters['max_percentile'] = (('time', 'lat', 'lon'), max_percentile_np)
        clusters['avg_percentile'] = (('time', 'lat', 'lon'), avg_percentile_np)

    return clusters, cluster_areas       

def run_ACCL_IMERG(ds, max_distance, cluster_start = 2, drop_extra_vals = False, temps = None, mfc = None):
    clusters = xr.full_like(ds, np.nan)
    clusters_np = clusters.percentile.values
    areas_np = clusters_np.copy()
    precip_np = clusters_np.copy()
    if not drop_extra_vals:
        #max_precip_np = clusters_np.copy()
        #avg_precip_np = clusters_np.copy()
        #tot_precip_np = clusters_np.copy()
        max_percentile_np = clusters_np.copy()
        avg_percentile_np = clusters_np.copy()

    lats = ds.lat.data
    lons = ds.lon.data
    dates = ds.time.data
    data_np = ds.percentile.values
    percentiles_np = ds.percentile.values
    #cluster_start = 2
    cluster_areas = {}
    for d, date in enumerate(dates):
        day_of_precip = data_np[d,:,:]
        day_of_percentile = percentiles_np[d,:,:]

        mask = (day_of_precip != 0) & (~np.isnan(day_of_precip))
        day_of_masked = day_of_precip.copy()
        day_of_masked[mask] = 1
        day_of_masked[~mask] = np.nan
        
        if not drop_extra_vals:
            #day_of_max_precip = day_of_masked.copy()
            #day_of_avg_precip = day_of_masked.copy()
            #day_of_tot_precip = day_of_masked.copy()
            day_of_max_percentile = day_of_masked.copy()
            day_of_avg_percentile = day_of_masked.copy()

        clustered_data, areas, day_of_cluster_areas = get_connected_clusters_on_day(day_of_masked, max_distance, 0.5, lats, lons, cluster_start)
        cluster_areas.update(day_of_cluster_areas)
        max_cluster = np.nanmax(clustered_data)
        if not np.isnan(max_cluster):
            cluster_start = int(max_cluster) + 1
        clusters_np[d,:,:] = clustered_data
        areas_np[d,:,:] = areas
        labels_today = np.unique(clustered_data)[:-1]
        if labels_today.size != 0:
            for label in labels_today:
                precip_data_for_label = np.where(clustered_data == label, day_of_precip, np.nan)
                percentile_data_for_label = np.where(clustered_data == label, day_of_percentile, np.nan)

                if not drop_extra_vals:
                    #max_precip = np.nanmax(precip_data_for_label)
                    #avg_precip = np.nanmean(precip_data_for_label)
                    #tot_precip = np.nansum(precip_data_for_label)
                    max_percentile = np.nanmax(percentile_data_for_label)
                    avg_percentile = np.nanmean(percentile_data_for_label)
                    
                    #day_of_max_precip = np.where(clustered_data == label, max_precip, day_of_max_precip)
                    #day_of_avg_precip = np.where(clustered_data == label, avg_precip, day_of_avg_precip)
                    #day_of_tot_precip = np.where(clustered_data == label, tot_precip, day_of_tot_precip)
                    day_of_max_percentile = np.where(clustered_data == label, max_percentile, day_of_max_percentile)
                    day_of_avg_percentile = np.where(clustered_data == label, avg_percentile, day_of_avg_percentile)

        if not drop_extra_vals:
            #max_precip_np[d,:,:] = day_of_max_precip
            #avg_precip_np[d,:,:] = day_of_avg_precip
            #tot_precip_np[d,:,:] = day_of_tot_precip
            max_percentile_np[d,:,:] = day_of_max_percentile
            avg_percentile_np[d,:,:] = day_of_avg_percentile

        if d % 100 == 0:
            print('\tDIST:', max_distance, '\t', date, '\t', len(list(cluster_areas.keys())))
            clusters['labels'] = (('time', 'lat', 'lon'), clusters_np)
            """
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
        #clusters['max_precip'] = (('time', 'lat', 'lon'), max_precip_np)
        #clusters['avg_precip'] = (('time', 'lat', 'lon'), avg_precip_np)
        #clusters['tot_precip'] = (('time', 'lat', 'lon'), tot_precip_np)
        clusters['max_percentile'] = (('time', 'lat', 'lon'), max_percentile_np)
        clusters['avg_percentile'] = (('time', 'lat', 'lon'), avg_percentile_np)

    return clusters, cluster_areas       


def run_ACCL_GPCP(ds, max_distance, cluster_start = 2, drop_extra_vals = False, temps = None, mfc = None):
    clusters = xr.full_like(ds, np.nan)
    clusters_np = clusters.percentile.values
    areas_np = clusters_np.copy()
    precip_np = clusters_np.copy()
    if not drop_extra_vals:
        #max_precip_np = clusters_np.copy()
        #avg_precip_np = clusters_np.copy()
        #tot_precip_np = clusters_np.copy()
        max_percentile_np = clusters_np.copy()
        avg_percentile_np = clusters_np.copy()

    lats = ds.lat.data
    lons = ds.lon.data
    dates = ds.time.data
    data_np = ds.percentile.values
    percentiles_np = ds.percentile.values
    #cluster_start = 2
    cluster_areas = {}
    for d, date in enumerate(dates):
        day_of_precip = data_np[d,:,:]
        day_of_percentile = percentiles_np[d,:,:]

        mask = (day_of_precip != 0) & (~np.isnan(day_of_precip))
        day_of_masked = day_of_precip.copy()
        day_of_masked[mask] = 1
        day_of_masked[~mask] = np.nan
        
        if not drop_extra_vals:
            #day_of_max_precip = day_of_masked.copy()
            #day_of_avg_precip = day_of_masked.copy()
            #day_of_tot_precip = day_of_masked.copy()
            day_of_max_percentile = day_of_masked.copy()
            day_of_avg_percentile = day_of_masked.copy()

        clustered_data, areas, day_of_cluster_areas = get_connected_clusters_on_day(day_of_masked, max_distance, 1, lats, lons, cluster_start)
        cluster_areas.update(day_of_cluster_areas)
        max_cluster = np.nanmax(clustered_data)
        if not np.isnan(max_cluster):
            cluster_start = int(max_cluster) + 1
        clusters_np[d,:,:] = clustered_data
        areas_np[d,:,:] = areas
        labels_today = np.unique(clustered_data)[:-1]
        if labels_today.size != 0:
            for label in labels_today:
                precip_data_for_label = np.where(clustered_data == label, day_of_precip, np.nan)
                percentile_data_for_label = np.where(clustered_data == label, day_of_percentile, np.nan)

                if not drop_extra_vals:
                    #max_precip = np.nanmax(precip_data_for_label)
                    #avg_precip = np.nanmean(precip_data_for_label)
                    #tot_precip = np.nansum(precip_data_for_label)
                    max_percentile = np.nanmax(percentile_data_for_label)
                    avg_percentile = np.nanmean(percentile_data_for_label)
                    
                    #day_of_max_precip = np.where(clustered_data == label, max_precip, day_of_max_precip)
                    #day_of_avg_precip = np.where(clustered_data == label, avg_precip, day_of_avg_precip)
                    #day_of_tot_precip = np.where(clustered_data == label, tot_precip, day_of_tot_precip)
                    day_of_max_percentile = np.where(clustered_data == label, max_percentile, day_of_max_percentile)
                    day_of_avg_percentile = np.where(clustered_data == label, avg_percentile, day_of_avg_percentile)

        if not drop_extra_vals:
            #max_precip_np[d,:,:] = day_of_max_precip
            #avg_precip_np[d,:,:] = day_of_avg_precip
            #tot_precip_np[d,:,:] = day_of_tot_precip
            max_percentile_np[d,:,:] = day_of_max_percentile
            avg_percentile_np[d,:,:] = day_of_avg_percentile

        if d % 100 == 0:
            print('\tDIST:', max_distance, '\t', date, '\t', len(list(cluster_areas.keys())))
            clusters['labels'] = (('time', 'lat', 'lon'), clusters_np)
            """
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
        #clusters['max_precip'] = (('time', 'lat', 'lon'), max_precip_np)
        #clusters['avg_precip'] = (('time', 'lat', 'lon'), avg_precip_np)
        #clusters['tot_precip'] = (('time', 'lat', 'lon'), tot_precip_np)
        clusters['max_percentile'] = (('time', 'lat', 'lon'), max_percentile_np)
        clusters['avg_percentile'] = (('time', 'lat', 'lon'), avg_percentile_np)

    return clusters, cluster_areas       
