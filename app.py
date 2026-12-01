"""WaterGuard AI - Streamlit dashboard.  Run:  streamlit run app.py"""
import calendar
import os
import pandas as pd
import streamlit as st
import folium
import streamlit.components.v1 as components
import waterguard as wg


def new_map(lat, lon, zoom=None):
    zoom = zoom or st.session_state.get("zoom", 14)
    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles=None)
    folium.TileLayer("https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", attr="Google",
                     name="Satellite").add_to(m)
    return m


def add_ee(m, image, vis, name):
    vis = dict(vis)
    pal = vis.get("palette")
    if pal and len(pal) == 1:
        vis["palette"] = pal * 2
    if pal:
        vis.setdefault("min", 0)
        vis.setdefault("max", 1)
    url = image.getMapId(vis)["tile_fetcher"].url_format
    folium.TileLayer(tiles=url, attr="Google Earth Engine", name=name, overlay=True, control=True).add_to(m)


def add_aoi(m, aoi):
    feat = {"type": "Feature", "geometry": aoi.getInfo(), "properties": {}}
    folium.GeoJson(feat, name="Study area",
                   style_function=lambda x: {"color": "yellow", "fill": False}).add_to(m)


def show(m, height=500):
    folium.LayerControl().add_to(m)
    components.html(m.get_root().render(), height=height)

st.set_page_config(page_title="WaterGuard AI", layout="wide")
st.title("WaterGuard AI")
st.caption("Satellite-based water change, flood context and conservation opportunity screening. "
           "Preliminary screening only - not real-time monitoring and not an engineering recommendation.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Study area")
    project = st.text_input("Earth Engine project ID", os.environ.get("EE_PROJECT", ""))
    lat = st.number_input("Lake centre latitude", value=17.3190, format="%.5f")
    lon = st.number_input("Lake centre longitude", value=78.3930, format="%.5f")
    radius = st.slider("Analysis radius (m)", 1000, 12000, 6000, 250)
    st.session_state["zoom"] = 14 if radius <= 3000 else 13 if radius <= 6000 else 12
    st.header("Season comparison")
    y1, y2 = st.slider("Years", 2018, 2026, (2019, 2026))
    m1, m2 = st.select_slider("Months (same window every year)", options=list(range(1, 13)), value=(1, 2))
    thr = st.slider("NDWI water threshold", -0.2, 0.4, 0.0, 0.05)
    run = st.button("Load / refresh", type="primary")

if not project:
    st.info("Enter your Earth Engine project ID in the sidebar to begin.")
    st.stop()


@st.cache_resource
def _init(p):
    wg.init(p)
    return True


_init(project)
years = list(range(y1, y2 + 1))


@st.cache_data(show_spinner="Querying Sentinel-2...")
def c_series(lat, lon, radius, y1, y2, m1, m2, thr):
    aoi = wg.make_aoi(lat, lon, radius)
    return wg.seasonal_series(aoi, list(range(y1, y2 + 1)), m1, m2, thr)


@st.cache_data(show_spinner="Querying CHIRPS rainfall...")
def c_rain(lat, lon, radius, y1, y2):
    aoi = wg.make_aoi(lat, lon, radius)
    return wg.rainfall_series(aoi, list(range(y1, y2 + 1)))


@st.cache_data(show_spinner="Computing flood extent...")
def c_flood_area(lat, lon, radius, pre, post):
    aoi = wg.make_aoi(lat, lon, radius)
    f = wg.flood_map(aoi, pre, post)
    if f["image"] is None:
        return {"area_ha": None, "n_pre": f["n_pre"], "n_post": f["n_post"]}
    return {"area_ha": wg.flood_area_ha(aoi, f["image"]), "n_pre": f["n_pre"], "n_post": f["n_post"]}


@st.cache_data(show_spinner="Screening candidate zones...")
def c_candidates(lat, lon, radius, wvals, use_flood, pre, post, cut):
    aoi = wg.make_aoi(lat, lon, radius)
    flood = wg.flood_map(aoi, pre, post)["image"] if use_flood else None
    res = wg.opportunity_score(aoi, flood, dict(zip(wg.DEFAULT_WEIGHTS.keys(), wvals)))
    cands = wg.top_candidates(res["score"], aoi, cut)
    for c in cands:
        c["why"] = wg.explain_point(res, c["lat"], c["lon"])
    return cands


def build_summary(series_df, rain_df, m1, m2):
    """Plain-language facts computed from the yearly data. Describes observations only."""
    v = series_df.dropna(subset=["area_ha"]).sort_values("year")
    if len(v) < 2:
        return []
    yrs, ar = v.year.astype(int).tolist(), v.area_ha.tolist()
    lo, hi = ar.index(min(ar)), ar.index(max(ar))
    win = f"{calendar.month_abbr[m1]}-{calendar.month_abbr[m2]}"
    lines = [f"Same-season ({win}) surface-water area was lowest in {yrs[lo]} ({ar[lo]:,.0f} ha) "
             f"and highest in {yrs[hi]} ({ar[hi]:,.0f} ha)."]
    diffs = [(ar[i] - ar[i - 1], yrs[i - 1], yrs[i]) for i in range(1, len(ar))]
    up, dn = max(diffs), min(diffs)
    if up[0] > 0:
        lines.append(f"Largest year-to-year increase: {up[1]} to {up[2]} ({up[0]:+,.0f} ha).")
    if dn[0] < 0:
        lines.append(f"Largest year-to-year decrease: {dn[1]} to {dn[2]} ({dn[0]:+,.0f} ha).")
    r = rain_df.dropna(subset=["rain_mm"])
    if len(r) and up[0] > 0:
        rr = dict(zip(r.year.astype(int), r.rain_mm))
        if up[2] in rr:
            lines.append(f"Monsoon (Jun-Oct) rainfall before {up[2]}: {rr[up[2]]:,.0f} mm "
                         f"(average over these years: {r.rain_mm.mean():,.0f} mm).")
    lines.append("These are observed surface-water areas, not stored volume, and they do not by themselves "
                 "prove what caused a change.")
    return lines


tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Water monitoring", "Flood analysis", "Conservation opportunities"])
aoi = wg.make_aoi(lat, lon, radius)

# ------------------------------------------------------------------ data
series = pd.DataFrame(c_series(lat, lon, radius, y1, y2, m1, m2, thr))
rain = pd.DataFrame(c_rain(lat, lon, radius, y1, y2))
valid = series.dropna(subset=["area_ha"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.subheader("Overview")
    if len(valid) >= 2:
        first, last = valid.iloc[0], valid.iloc[-1]
        ch = wg.pct_change(first.area_ha, last.area_ha)
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Water area {int(first.year)}", f"{first.area_ha:.1f} ha")
        c2.metric(f"Water area {int(last.year)}", f"{last.area_ha:.1f} ha",
                  None if ch is None else f"{ch:+.1f}%")
        r = rain.dropna(subset=["rain_mm"])
        if len(r) >= 2:
            c3.metric(f"Monsoon rainfall before {int(r.iloc[-1].year)}", f"{r.iloc[-1].rain_mm:.0f} mm",
                      f"{r.iloc[-1].rain_mm - r.rain_mm.mean():+.0f} mm vs period mean")
        st.caption("Same-season comparison. Surface-water AREA only - not stored volume. "
                   "CHIRPS is a ~5 km grid: regional context, not lake-level rainfall.")
        st.info("\n".join(f"- {t}" for t in build_summary(series, rain, m1, m2)))
        yearly = series.merge(rain, on="year", how="left").rename(columns={
            "images": "usable_images", "area_ha": "water_area_ha", "rain_mm": "monsoon_rain_before_mm"})
        yearly["lat"], yearly["lon"], yearly["radius_m"], yearly["ndwi_threshold"] = lat, lon, radius, thr
        st.download_button("Download yearly table (CSV)", yearly.to_csv(index=False).encode("utf-8"),
                           "waterguard_yearly.csv", "text/csv")
    else:
        st.warning("Not enough cloud-free images in the chosen windows. Widen the months or cloud limit.")
    m = new_map(lat, lon)
    add_aoi(m, aoi)
    show(m, 450)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("Water change (Sentinel-2 NDWI)")
    st.dataframe(series.rename(columns={"images": "usable images", "area_ha": "water area (ha)"}),
                 hide_index=True)
    if len(valid):
        st.line_chart(valid.assign(year=valid.year.astype(str)).set_index("year")["area_ha"])
    if len(rain.dropna()):
        st.caption("Rainfall = previous monsoon (Jun-Oct) before each year's water measurement.")
        st.bar_chart(rain.dropna().assign(year=rain.dropna().year.astype(str)).set_index("year")["rain_mm"])
    ya, yb = st.select_slider("Compare two years on the map", options=years,
                              value=(years[0], years[-1]))
    _, wa, na = wg.ndwi_image(aoi, *wg.season_dates(ya, m1, m2), thr)
    _, wb, nb = wg.ndwi_image(aoi, *wg.season_dates(yb, m1, m2), thr)
    if na and nb:
        m = new_map(lat, lon)
        add_aoi(m, aoi)
        add_ee(m, wa.selfMask(), {"palette": ["#1f77b4"]}, f"Water {ya}")
        add_ee(m, wb.selfMask(), {"palette": ["#ff7f0e"]}, f"Water {yb}")
        add_ee(m, wa.And(wb.Not()).selfMask(), {"palette": ["#d62728"]}, f"Lost {ya}->{yb}")
        add_ee(m, wb.And(wa.Not()).selfMask(), {"palette": ["#2ca02c"]}, f"Gained {ya}->{yb}")
        show(m, 500)
    else:
        st.warning("One of the selected years has no usable imagery.")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Flood event analysis (Sentinel-1, historical event)")
    st.caption("Replace the example dates with a documented event for YOUR area. "
               "Output is possible inundation extent, not flood depth.")
    c1, c2 = st.columns(2)
    pre = (c1.text_input("Pre-event start", "2020-09-15"), c1.text_input("Pre-event end", "2020-10-08"))
    post = (c2.text_input("Post-event start", "2020-10-14"), c2.text_input("Post-event end", "2020-10-26"))
    if st.button("Run flood analysis"):
        st.session_state["flood"] = True
    if st.session_state.get("flood"):
        stats = c_flood_area(lat, lon, radius, pre, post)
        if stats["area_ha"] is None:
            st.warning(f"Not enough Sentinel-1 scenes (pre={stats['n_pre']}, post={stats['n_post']}). Widen the dates.")
        else:
            st.metric("Possible inundation (excl. permanent water)", f"{stats['area_ha']:.1f} ha")
            st.caption(f"Scenes used: {stats['n_pre']} pre, {stats['n_post']} post.")
            f = wg.flood_map(aoi, pre, post)["image"]
            m = new_map(lat, lon)
            add_aoi(m, aoi)
            add_ee(m, f, {"palette": ["#00e5ff"]}, "Possible inundation")
            show(m, 500)

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader("Flood-to-Storage opportunity screening")
    st.warning("PRELIMINARY SCREENING SCORE. Candidates need field assessment: soil, geology, ownership, "
               "drainage, contamination, environmental constraints and an engineering survey.")
    st.write("Provisional weights (edit, then have a local expert review them):")
    cols = st.columns(5)
    wvals = tuple(cols[i].slider(k, 0.0, 1.0, v, 0.05)
                  for i, (k, v) in enumerate(wg.DEFAULT_WEIGHTS.items()))
    cut = st.slider("Candidate score cut-off", 0.4, 0.9, 0.65, 0.05)
    use_flood = st.checkbox("Use flood evidence from the Flood tab dates", value=False)
    if st.button("Run screening"):
        st.session_state["screen"] = True
    if st.session_state.get("screen"):
        fl = wg.flood_map(aoi, pre, post)["image"] if use_flood else None
        res = wg.opportunity_score(aoi, fl, dict(zip(wg.DEFAULT_WEIGHTS.keys(), wvals)))
        m = new_map(lat, lon)
        add_aoi(m, aoi)
        add_ee(m, res["score"], {"min": 0, "max": 1,
            "palette": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]},
            "Screening score")
        cands = c_candidates(lat, lon, radius, wvals, use_flood, pre, post, cut)
        for c in cands:
            folium.Marker([c["lat"], c["lon"]], popup=f"Candidate {c['rank']}").add_to(m)
        show(m, 500)
        if cands:
            st.dataframe(pd.DataFrame(cands).drop(columns=["why"]), hide_index=True)
            rows = []
            for c in cands:
                row = {k: v for k, v in c.items() if k != "why"}
                for f, d in c["why"].items():
                    row[f"{f}_value"], row[f"{f}_contribution"] = d["value"], d["contribution"]
                rows.append(row)
            st.download_button("Download candidates (CSV)", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                               "waterguard_candidates.csv", "text/csv")
            pick = st.selectbox("Explain candidate", [c["rank"] for c in cands])
            why = next(c["why"] for c in cands if c["rank"] == pick)
            st.table(pd.DataFrame(why).T)
            st.caption("value = factor score 0-1 (1 = more favourable); contribution = value x weight.")
        else:
            st.info("No zone passed the cut-off. Lower it or widen the study area.")
