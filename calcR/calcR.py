"""
Per-planning-area passenger catchment radius R  ->  3-arcsec GeoTIFF (EPSG:4326).

Method (Option B):
  1. For every station, find the distance to its 2nd-nearest *other* station
     (city-wide neighbours; falls back to nearest if only one other exists).
  2. R(zone) = mean of that distance over stations located inside the zone.
  3. R is capped at R_MAX (default 800 m). Zones without any station get R_MAX.
  4. Every grid cell takes the R of the zone containing its centre.

Only needs numpy, scipy, pillow, tifffile (no GDAL/geopandas).
"""
import json, csv, sys
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
import tifffile

ZONES   = "MasterPlan2025PlanningAreaBoundaryNoSea.geojson"
STNS    = "singapore_mrt_lrt.geojson"
OUT_TIF = "catchment_R_3arcsec.tif"
OUT_CSV = "catchment_R_by_zone.csv"
ZONE_FIELD = "PLN_AREA_N"
R_MAX   = 800.0            # metres, upper cap
K_NEIGHBOUR = 2            # 2nd nearest station
RES     = 3.0 / 3600.0     # 3 arcsec in degrees
NODATA  = -9999.0

# ---------------------------------------------------------------- load
zones = json.load(open(ZONES))["features"]
stns  = json.load(open(STNS))["features"]
stn_ll = np.array([f["geometry"]["coordinates"][:2] for f in stns if f["geometry"]["type"] == "Point"])

def polys(geom):
    """yield polygons as list of rings (first = exterior)"""
    if geom["type"] == "Polygon":
        yield geom["coordinates"]
    else:
        yield from geom["coordinates"]

# ---------------------------------------------------------------- distances
lat0 = np.deg2rad(stn_ll[:, 1].mean())
M_LAT = 111_132.0
M_LON = 111_320.0 * np.cos(lat0)
xy = np.column_stack([stn_ll[:, 0] * M_LON, stn_ll[:, 1] * M_LAT])   # local metres (error << 0.1% here)

tree = cKDTree(xy)
k = min(K_NEIGHBOUR + 1, len(xy))               # +1: the point itself
d, _ = tree.query(xy, k=k)
d_k = d[:, -1]                                   # = 2nd nearest other (or nearest if only 1 other)

# ---------------------------------------------------------------- station -> zone
def ring_mask_points(ring, pts):
    """vectorised even-odd point-in-ring test"""
    ring = np.asarray(ring)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    x1, y1 = ring[:-1, 0], ring[:-1, 1]
    x2, y2 = ring[1:, 0], ring[1:, 1]
    for a, b, c, e in zip(x1, y1, x2, y2):
        cond = (b > y) != (e > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (c - a) * (y - b) / (e - b) + a
        inside ^= cond & (x < xint)
    return inside

def in_geom(geom, pts):
    res = np.zeros(len(pts), bool)
    for rings in polys(geom):
        m = ring_mask_points(rings[0], pts)
        for hole in rings[1:]:
            m &= ~ring_mask_points(hole, pts)
        res |= m
    return res

names = [z["properties"][ZONE_FIELD] for z in zones]
stn_zone = np.full(len(stn_ll), -1)
for i, z in enumerate(zones):
    stn_zone[(stn_zone < 0) & in_geom(z["geometry"], stn_ll)] = i
print(f"{(stn_zone < 0).sum()} of {len(stn_ll)} stations fall outside every zone (ignored for zone means)")

# ---------------------------------------------------------------- R per zone
rows, R_zone = [], np.zeros(len(zones))
for i, n in enumerate(names):
    sel = stn_zone == i
    if sel.any():
        raw = d_k[sel].mean()
        R = min(raw / 2.0, R_MAX); note = "capped" if raw / 2.0 > R_MAX else ""
    else:
        raw, R, note = np.nan, R_MAX, "no stations -> cap"
    R_zone[i] = R
    rows.append([n, int(sel.sum()), None if np.isnan(raw) else round(raw, 1), round(R, 1), note])
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["zone", "n_stations", "raw_mean_dist_m", "R_m", "note"]); w.writerows(sorted(rows))

# ---------------------------------------------------------------- raster grid (aligned to 3" multiples)
allc = np.vstack([np.asarray(r) for z in zones for p in polys(z["geometry"]) for r in p[:1]])
minx = np.floor(allc[:, 0].min() / RES) * RES
maxx = np.ceil(allc[:, 0].max() / RES) * RES
miny = np.floor(allc[:, 1].min() / RES) * RES
maxy = np.ceil(allc[:, 1].max() / RES) * RES
W = int(round((maxx - minx) / RES)); H = int(round((maxy - miny) / RES))
print("grid", W, "x", H)

grid = np.full((H, W), NODATA, np.float32)
# pixel-centre sampling: pixel (c,r) centre is at (c+0.5, r+0.5) in pixel coords; PIL treats integer
# coords as pixel centres, so shift polygon coords by -0.5.
def to_px(ring):
    ring = np.asarray(ring)
    return [(float(x), float(y)) for x, y in zip((ring[:, 0] - minx) / RES - 0.5, (maxy - ring[:, 1]) / RES - 0.5)]

for i, z in enumerate(zones):
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    for rings in polys(z["geometry"]):
        dr.polygon(to_px(rings[0]), fill=1)
        for hole in rings[1:]:
            dr.polygon(to_px(hole), fill=0)
    m = np.array(img, bool) & (grid == NODATA)
    grid[m] = R_zone[i]

# ---------------------------------------------------------------- write GeoTIFF (EPSG:4326)
geokeys = (1, 1, 0, 4,
           1024, 0, 1, 2,        # GTModelType = Geographic
           1025, 0, 1, 1,        # GTRasterType = PixelIsArea
           2048, 0, 1, 4326,     # GeographicType = WGS84
           2054, 0, 1, 9102)     # angular units = degree
extratags = [
    (33550, "d", 3, (RES, RES, 0.0), True),                    # ModelPixelScale
    (33922, "d", 6, (0.0, 0.0, 0.0, minx, maxy, 0.0), True),   # ModelTiepoint (top-left corner)
    (34735, "H", len(geokeys), geokeys, True),                 # GeoKeyDirectory
    (42113, "s", 0, str(int(NODATA)), True),                   # GDAL_NODATA
]
tifffile.imwrite(OUT_TIF, grid, photometric="minisblack", compression="deflate",
                 tile=(256, 256), extratags=extratags, metadata=None)
print("wrote", OUT_TIF)
valid = grid != NODATA
print(f"valid cells {valid.sum()}  R range {grid[valid].min():.1f}-{grid[valid].max():.1f} m")
