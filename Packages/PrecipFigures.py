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

from matplotlib import rc
plt.style.use('ggplot')
plt.rcParams['font.family'] = 'Dubai'

#########################################################################

"""
Useful code: checking what fonts are available on a system:


import matplotlib.font_manager
from IPython.core.display import HTML

def make_html(fontname):
    return "<p>{font}: <span style='font-family:{font}; font-size: 24px;'>{font}</p>".format(font=fontname)

code = "\n".join([make_html(font) for font in sorted(set([f.name for f in matplotlib.font_manager.fontManager.ttflist]))])

HTML("<div style='column-count: 2;'>{}</div>".format(code))

"""

#########################################################################
def show_basic_USmap(data, title, colorbar_label, cmap = 'rainbow', vmin = 0, vmax = None, extend = 'max'):
    fig = plt.gcf()
    mapcrs = ccrs.PlateCarree()
    datacrs = ccrs.PlateCarree()
    fig,axes = plt.subplots(figsize=(6, 4), subplot_kw={'projection': mapcrs})
    axes = plt.gca()
    axes.set_extent([233, 295, 24, 50], ccrs.PlateCarree())
    axes.add_feature(cfeature.COASTLINE.with_scale('110m'), edgecolor='gray')
    axes.add_feature(cfeature.STATES.with_scale('50m'), edgecolor='gray')
    pcm = plt.pcolormesh(data['lon'], data['lat'], data, transform=datacrs,
       cmap=cmap, vmin=vmin, vmax = vmax)
    plt.title(title, fontweight='bold')
    cbar = plt.colorbar(pcm, orientation='horizontal', label=colorbar_label, extend=extend, pad=0.05, aspect=40)
    plt.tight_layout()
    plt.show()

def show_basic_USmap_sig(data, title, cbar_label, cmap = 'rainbow', vmin = 0, vmax = None, cbar_extend = 'max', hatching=None, title_size = 14, cbar_orientation = 'horizontal'):
    """
    Function to plot a DataArray on a Cartopy map.
    
    Parameters:
    - ax: The matplotlib axis with Cartopy projection.
    - data: The xarray DataArray to be plotted.
    - title: The title of the plot.
    - cmap: The colormap to use.
    - vmin, vmax: The color range for the plot.
    - cbar_extend: The colorbar extend option.
    - cbar_label: The label for the colorbar.
    - hatching: Optional DataArray for hatching significant cells.
    """

    ax = plt.gca()
    # Plot data using pcolormesh
    
    im = data.plot.pcolormesh(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        add_colorbar=False
    )
    
    
    # Set title and add coastlines/states
    ax.set_title(title, fontsize=title_size)
    ax.add_feature(cfeature.COASTLINE.with_scale('110m'), edgecolor='gray')
    ax.add_feature(cfeature.STATES.with_scale('50m'), edgecolor='gray')
    ax.set_extent([233, 295, 24, 50], ccrs.PlateCarree())

    # Add hatching if provided (typically for significant trends)
    if hatching is not None:
        im2 = ax.contourf(
            data['lon'], data['lat'], hatching, 
            #levels=[0.5, 1.5], 
            hatches=['////'], 
            colors='none', transform=ccrs.PlateCarree()
        )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, orientation=cbar_orientation, extend=cbar_extend, pad=0.05)
    cbar.set_label(cbar_label, fontsize = title_size/1.1)

def show_rgba_USmap(data, title, cbar_label=None, extent=[233, 295, 24, 50], hatching=None):
    """
    Function to plot RGBA colors on a Cartopy map.
    
    Parameters:
    - data: The xarray DataArray or numpy array of RGBA values.
    - title: The title of the plot.
    - cbar_label: The label for the colorbar (not used for RGBA but kept for consistency).
    - extent: The extent of the map in [lon_min, lon_max, lat_min, lat_max].
    - hatching: Optional DataArray for hatching significant cells.
    """

    ax = plt.gca()

    # Plot RGBA data on the map
    im = ax.imshow(
        data,
        transform=ccrs.PlateCarree(),
        extent=[data.lon.min(), data.lon.max(), data.lat.min(), data.lat.max()],
        origin='upper'
    )
    
    # Set title and add coastlines/states
    ax.set_title(title, fontsize=14)
    ax.add_feature(cfeature.COASTLINE.with_scale('110m'), edgecolor='gray')
    ax.add_feature(cfeature.STATES.with_scale('50m'), edgecolor='gray')
    ax.set_extent(extent, ccrs.PlateCarree())
    print(hatching)
    # Add hatching if provided
    if hatching is not None:
        print("HERE")
        ax.contourf(
            data.lon, data.lat, hatching, 
            levels=[0.5, 1.5], hatches=['/////'], 
            colors='none', transform=ccrs.PlateCarree()
        )
    
    # Note: Since this is an RGBA plot, there is no colorbar needed for the colors
