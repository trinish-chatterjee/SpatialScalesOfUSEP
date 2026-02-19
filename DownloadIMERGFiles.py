import xarray as xr
import os
import time
import earthaccess
from pydap.net import create_session
import numpy as np

# ==============================
# USER SETTINGS
# ==============================
short_name = "GPM_3IMERGDF"
version = "07"
start_date = "1998-01-01"
end_date = "2024-12-31"  # <-- change this to last date you want
lon_min, lat_min, lon_max, lat_max = (-149.95, 15.05, -45.05, 59.95)
output_folder = "raw_IMERG"
os.makedirs(output_folder, exist_ok=True)

# ==============================
# Authenticate
# ==============================
my_session = create_session()

# ==============================
# Loop through days
# ==============================
date_range = np.arange(
    np.datetime64(start_date), np.datetime64(end_date) + 1
)

for day in date_range:
    day_str = str(day)
    outfile = os.path.join(output_folder, f"IMERG_{day_str}.nc4")
    if os.path.exists(outfile):
        print(f"✅ Already have {outfile}, skipping...")
        continue
    else:
        print(f"⌛ Getting {outfile}...")

    # ------------------------------
    # Search for that day's granule
    # ------------------------------
    results = earthaccess.search_data(
        short_name=short_name,
        version=version,
        temporal=(day_str, day_str),
    )
    opendap_urls = []
    for item in results:
        for urls in item["umm"]["RelatedUrls"]:
            if "OPENDAP" in urls.get("Description", "").upper():
                url = urls["URL"].replace("https", "dap4")
                opendap_urls.append(url)
    if not opendap_urls:
        print(f"No OPeNDAP URL found for {day_str}")
        continue
    # ------------------------------
    # Download & clean variable names
    # ------------------------------
    try:
        ds = xr.open_mfdataset(opendap_urls, engine="pydap", session=my_session)
    except OSError as e:
        print(f"Error opening dataset for {day_str}: {e}")
        continue

    print(f"⌛ Processing {outfile}...")
    precip = ds["precipitation"].compute()
    # Remove slashes from coords & dims, keep dims indexed
    dims_map = {d: d.replace("/", "") for d in precip.dims if "/" in d}
    coords_map = {c: c.replace("/", "") for c in precip.coords if "/" in c}
    precip = precip.rename(coords_map)
    for old_dim, new_dim in dims_map.items():
        precip = precip.swap_dims({old_dim: new_dim})
    if precip.name and "/" in precip.name:
        precip.name = precip.name.replace("/", "")

    # ------------------------------
    # Spatial subset
    # ------------------------------
    precip = precip.sel(
        lon=slice(lon_min, lon_max),
        lat=slice(lat_min, lat_max)  # note: reverse if lat decreasing
    )

    # ------------------------------
    # Save file
    # ------------------------------
    print(f"⌛ Writing {outfile}...")
    precip.to_netcdf(outfile)
    print(f"Saved {outfile}")

    # ------------------------------
    # Delay before next day
    # ------------------------------
    time.sleep(1)
