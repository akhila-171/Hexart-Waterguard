"""WaterGuard AI - analysis engine (Google Earth Engine + Python).

Modules
  1. Water change      : Sentinel-2 NDWI, same-season comparison across years
  2. Rainfall context  : CHIRPS seasonal totals
  3. Flood mapping     : Sentinel-1 before/after (threshold method)
  4. Opportunity screen: explainable weighted score -> "candidate for field assessment"

All outputs are PRELIMINARY SCREENING results, not engineering recommendations.
"""
import ee

# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------

def init(project=None):
    """Initialise Earth Engine. Authenticates on first run."""
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def make_aoi(lat, lon, radius_m):
    """Circular study area around a lake centre point."""
    return ee.Geometry.Point([lon, lat]).buffer(radius_m)


def season_dates(year, m1, m2):
    """Start/end date strings for months m1..m2 (inclusive) of a year. Needs m1 <= m2."""
    start = f"{year}-{m1:02d}-01"
    end = f"{year}-{m2 + 1:02d}-01" if m2 < 12 else f"{year + 1}-01-01"
    return start, end


# ----------------------------------------------------------------------------
# Module 1 - Water change (Sentinel-2 NDWI)
# ----------------------------------------------------------------------------

def _mask_s2(img):
    """Mask clouds (8, 9) and cirrus (10) using the SCL band.
    Class 3 (cloud shadow) is deliberately NOT masked: Sen2Cor often mislabels deep, dark water
    as cloud shadow, which would delete the deepest part of a reservoir. Real shadows over land
    are transient and drop out of the median composite."""
    scl = img.select("SCL")
    bad = scl.eq(8).Or(scl.eq(9)).Or(scl.eq(10))
    return img.updateMask(bad.Not())


def s2_collection(aoi, start, end, max_cloud=40):
    return (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(_mask_s2)
    )


def ndwi_image(aoi, start, end, threshold=0.0, max_cloud=40):
    """Return (ndwi, water_mask, n_images). Median composite of the window.
    NDWI = (Green - NIR) / (Green + NIR) = (B3 - B8) / (B3 + B8).
    Returns (None, None, 0) if no usable image exists."""
    col = s2_collection(aoi, start, end, max_cloud)
    n = col.size().getInfo()
    if n == 0:
        return None, None, 0
    ndwi = col.median().normalizedDifference(["B3", "B8"]).rename("NDWI").clip(aoi)
    water = ndwi.gt(threshold).rename("water")
    return ndwi, water, n


def water_area_ha(aoi, start, end, threshold=0.0, max_cloud=40):
    ndwi, water, n = ndwi_image(aoi, start, end, threshold, max_cloud)
    if n == 0:
        return {"images": 0, "area_ha": None}
    res = (
        ee.Image.pixelArea().updateMask(water)
        .reduceRegion(ee.Reducer.sum(), aoi, scale=10, maxPixels=1e9, bestEffort=True)
        .getInfo()
    )
    area_m2 = res.get("area") or 0
    return {"images": n, "area_ha": area_m2 / 10000.0}


def seasonal_series(aoi, years, m1, m2, threshold=0.0):
    """Water area for the SAME season in each year (avoids seasonal bias)."""
    rows = []
    for y in years:
        start, end = season_dates(y, m1, m2)
        rows.append({"year": y, **water_area_ha(aoi, start, end, threshold)})
    return rows


def pct_change(old, new):
    if old in (None, 0) or new is None:
        return None
    return (new - old) / old * 100.0


# ----------------------------------------------------------------------------
# Module 2 - Rainfall context (CHIRPS)
# ----------------------------------------------------------------------------

def rainfall_series(aoi, years, m1=6, m2=10, prev_year=True):
    """Monsoon rainfall total (mm) BEFORE each year's water measurement (default Jun-Oct of year-1),
    because Jan-Feb lake area reflects the previous monsoon. CHIRPS is ~5 km: regional context only."""
    col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    out = []
    for y in years:
        start, end = season_dates(y - 1 if prev_year else y, m1, m2)
        total = col.filterDate(start, end).sum()
        # Read the CHIRPS pixel at the lake centre (the study circle is smaller than one ~5.5 km pixel)
        v = (
            total.reduceRegion(ee.Reducer.first(), aoi.centroid(1), scale=5566)
            .get("precipitation")
            .getInfo()
        )
        out.append({"year": y, "rain_mm": v})
    return out


# ----------------------------------------------------------------------------
# Module 3 - Flood mapping (Sentinel-1 SAR, threshold method)
# ----------------------------------------------------------------------------

def _s1(aoi, start, end, orbit=None):
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    )
    if orbit:  # "ASCENDING" or "DESCENDING" - keep the same for pre and post
        col = col.filter(ee.Filter.eq("orbitProperties_pass", orbit))
    return col.select("VV")


def flood_map(aoi, pre, post, diff_db=-3.0, water_db=-15.0, orbit=None):
    """pre/post = (start, end) date strings. Returns dict(image, n_pre, n_post).
    Flooded = post is dark (< water_db) AND dropped by > |diff_db| versus pre.
    Permanent water (JRC occurrence >= 80%) and steep slopes (> 5 deg) are excluded."""
    pre_col, post_col = _s1(aoi, *pre, orbit), _s1(aoi, *post, orbit)
    n_pre, n_post = pre_col.size().getInfo(), post_col.size().getInfo()
    if n_pre == 0 or n_post == 0:
        return {"image": None, "n_pre": n_pre, "n_post": n_post}

    pre_img = pre_col.median().focal_median(30, "circle", "meters")
    post_img = post_col.median().focal_median(30, "circle", "meters")
    diff = post_img.subtract(pre_img)

    flooded = post_img.lt(water_db).And(diff.lt(diff_db))
    permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    flooded = flooded.And(permanent.Not()).And(slope.lt(5))
    return {"image": flooded.selfMask().rename("flood").clip(aoi), "n_pre": n_pre, "n_post": n_post}


def flood_area_ha(aoi, flood_img):
    res = (
        ee.Image.pixelArea().updateMask(flood_img)
        .reduceRegion(ee.Reducer.sum(), aoi, scale=10, maxPixels=1e9, bestEffort=True)
        .getInfo()
    )
    return (res.get("area") or 0) / 10000.0


# ----------------------------------------------------------------------------
# Module 4 - Flood-to-Storage opportunity screening (explainable score)
# ----------------------------------------------------------------------------
# PROVISIONAL weights - document them, then ask a local expert to review them.
DEFAULT_WEIGHTS = {
    "slope": 0.25,        # gentle terrain
    "depression": 0.30,   # lower than surroundings -> runoff tends to collect
    "proximity": 0.20,    # near an existing water body
    "flood": 0.15,        # near observed excess water
    "landcover": 0.10,    # land cover compatible with intervention
}


def _clamp01(img):
    return img.max(0).min(1)


def opportunity_score(aoi, flood=None, weights=None):
    """Returns dict(score, factors, weights). Each factor is scaled 0..1 (1 = better).
    If no flood image is given, the flood factor is dropped and weights renormalised."""
    w = dict(weights or DEFAULT_WEIGHTS)
    if flood is None:
        w.pop("flood", None)
    total = sum(w.values()) or 1.0
    w = {k: v / total for k, v in w.items()}

    dem = ee.Image("USGS/SRTMGL1_003")
    slope = ee.Terrain.slope(dem)
    slope_s = _clamp01(ee.Image(1).subtract(slope.divide(10)))            # 0 deg ->1, 10+ deg ->0

    # Depression index: how many metres below the 500 m neighbourhood mean (proxy for runoff collection)
    depression = dem.focal_mean(500, "circle", "meters").subtract(dem)
    depression_s = _clamp01(depression.divide(10))                         # 10 m lower -> 1

    perm = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)
    dist = perm.distance(ee.Kernel.euclidean(3000, "meters")).unmask(3000)
    proximity_s = _clamp01(ee.Image(1).subtract(dist.divide(3000)))

    if flood is not None:
        near_flood = flood.unmask(0).focal_max(500, "circle", "meters")
        flood_s = near_flood.gt(0).multiply(1.0)
    else:
        flood_s = ee.Image(0)

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    # tree, shrub, grass, crop, built, bare, snow/ice, water, wetland, mangrove, moss
    lc_s = wc.remap([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100],
                    [0.5, 0.8, 1.0, 1.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.2], 0)

    factors = ee.Image.cat([
        slope_s.rename("slope"), depression_s.rename("depression"),
        proximity_s.rename("proximity"), flood_s.rename("flood"), lc_s.rename("landcover"),
    ]).clip(aoi)

    score = ee.Image(0)
    for k, wk in w.items():
        score = score.add(factors.select(k).multiply(wk))
    # Exclude land that is already water: seasonal lake bed (JRC occurrence >= 5%) and detected flood pixels.
    # Candidates should be land NEXT TO water, not the lake's own bed.
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    already_water = occ.gte(5)
    if flood is not None:
        already_water = already_water.Or(flood.unmask(0).gt(0))
    score = (score.updateMask(lc_s.gt(0))            # exclude built-up / water / wetland land cover
                  .updateMask(already_water.Not())
                  .rename("score").clip(aoi))
    return {"score": score, "factors": factors, "weights": w}


def top_candidates(score, aoi, thr=0.65, n=5, min_ha=0.5):
    """Vectorise high-score zones and return the n largest as plain dicts."""
    mask = score.gte(thr).selfMask().rename("c")
    vec = mask.reduceToVectors(geometry=aoi, scale=30, geometryType="polygon",
                               eightConnected=True, maxPixels=1e9, bestEffort=True)
    vec = score.reduceRegions(collection=vec, reducer=ee.Reducer.mean(), scale=30)
    vec = vec.map(lambda f: f.set("area_ha", f.geometry().area(1).divide(10000))
                              .set("centroid", f.geometry().centroid(1).coordinates()))
    vec = vec.filter(ee.Filter.gte("area_ha", min_ha)).sort("area_ha", False).limit(n)
    feats = vec.getInfo()["features"]
    return [{"rank": i + 1,
             "lat": f["properties"]["centroid"][1], "lon": f["properties"]["centroid"][0],
             "area_ha": round(f["properties"]["area_ha"], 2),
             "mean_score": round(f["properties"]["mean"], 3)}
            for i, f in enumerate(feats)]


def explain_point(res, lat, lon):
    """Per-factor value (0..1) and weighted contribution at a candidate location."""
    vals = res["factors"].reduceRegion(ee.Reducer.first(), ee.Geometry.Point([lon, lat]), 30).getInfo()
    return {k: {"value": round(vals.get(k) or 0, 2),
                "weight": round(w, 2),
                "contribution": round((vals.get(k) or 0) * w, 3)} for k, w in res["weights"].items()}


# ----------------------------------------------------------------------------
# Quick test:  python waterguard.py   (set EE_PROJECT env var first)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    init(os.environ.get("EE_PROJECT"))
    LAT, LON, RADIUS = 17.3190, 78.3400, 6000   # Himayat Sagar, centred on the water - change to your own lake if different
    aoi = make_aoi(LAT, LON, RADIUS)
    print("Water area, Jan-Feb each year:")
    for r in seasonal_series(aoi, range(2019, 2027), 1, 2):
        print(r)
    print("Monsoon (Jun-Oct) rainfall before each year, mm:")
    for r in rainfall_series(aoi, range(2019, 2027)):
        print(r)
