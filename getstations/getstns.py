#!/usr/bin/env python3
"""
Build a Singapore MRT + LRT station point GeoJSON from the official URA
"Master Plan 2025 Rail Station Layer" on data.gov.sg (dataset d_2c06c9fe8ae724b5d33efa1f203e2c38).
NOT OpenStreetMap. Standard library only.

The layer holds station outline polygons with attributes RAIL_TYPE (MRT/LRT), NAME, GRND_LEVEL.
Each polygon is converted to a point (area-weighted centroid).

Usage:
    python fetch_sg_rail_stations.py                       # download + build
    python fetch_sg_rail_stations.py --from-file MP25_rail.geojson   # use a manually downloaded copy
    python fetch_sg_rail_stations.py --no-dedupe           # one point per outline polygon
    python fetch_sg_rail_stations.py --merge-cross-type    # also merge MRT+LRT stations of the same name
    python fetch_sg_rail_stations.py --api-key YOUR_KEY    # optional, higher rate limits
"""
import argparse, json, math, re, sys, time, urllib.request

DATASET_ID = "d_2c06c9fe8ae724b5d33efa1f203e2c38"
POLL_URL = f"https://api-open.data.gov.sg/v1/public/api/datasets/{DATASET_ID}/poll-download"


def http_json(url, api_key=None, retries=4):
    headers = {"User-Agent": "sg-rail-fetch/2.0"}
    if api_key:
        headers["x-api-key"] = api_key
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return json.load(r)
        except Exception as e:           # 429 rate limits are common without a key
            last = e
            time.sleep(3 * (i + 1))
    sys.exit(f"Request failed for {url}: {last}\n"
             f"Download the GEOJSON manually from https://data.gov.sg/datasets/{DATASET_ID}/view "
             f"and re-run with --from-file <path>.")


def download(api_key=None):
    meta = http_json(POLL_URL, api_key)
    if meta.get("code") != 0:
        sys.exit(f"data.gov.sg error: {meta.get('errMsg')}")
    return http_json(meta["data"]["url"], api_key)


def ring_centroid(ring):
    """area-weighted centroid of a lon/lat ring (local equirectangular; fine at this scale)."""
    k = math.cos(math.radians(ring[0][1]))
    pts = [(x * k, y) for x, y in ring]
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        c = x0 * y1 - x1 * y0
        a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    if abs(a) < 1e-18:                    # degenerate -> plain mean
        return sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring), 0.0
    a *= 0.5
    return cx / (6 * a) / k, cy / (6 * a), abs(a)


def geom_centroid(g):
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else None
    if polys is None:
        if g["type"] == "Point":
            return g["coordinates"][0], g["coordinates"][1]
        return None
    sx = sy = sw = 0.0
    for rings in polys:
        x, y, a = ring_centroid(rings[0])
        sx += x * a; sy += y * a; sw += a
    if sw == 0:
        x, y, _ = ring_centroid(polys[0][0]); return x, y
    return sx / sw, sy / sw


def hav(a, b):
    p1, p2 = math.radians(a[1]), math.radians(b[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 12742000 * math.asin(math.sqrt(h))


CODE_RE = re.compile(r"^[A-Za-z]{1,3}\d+$")      # placeholder names such as "De1", "Ns6"


def norm_name(name):
    """'Bishan Interchange' and 'Bishan' are the same station."""
    n = re.sub(r"\s+interchange$", "", name.strip(), flags=re.I)
    return re.sub(r"\s+", " ", n).lower()


def dedupe_stations(feats, radius=500.0, merge_cross_type=False):
    """Merge duplicate station points.

    Interchanges are drawn as one outline per line, so one station appears several times
    (and sometimes as 'X' and 'X Interchange'). Points are merged when they share the same
    normalised name (and the same rail type, unless merge_cross_type) AND lie within `radius`
    metres of each other (single-linkage), so genuinely different stations that happen to
    share a name far apart are kept. The merged point is the mean of its members.
    """
    key = lambda f: (norm_name(f["properties"]["name"]),
                     "" if merge_cross_type else f["properties"]["rail_category"])
    parent = list(range(len(feats)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    groups = {}
    for i, f in enumerate(feats):
        groups.setdefault(key(f), []).append(i)
    for idx in groups.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if hav(feats[idx[a]]["geometry"]["coordinates"], feats[idx[b]]["geometry"]["coordinates"]) <= radius:
                    parent[find(idx[a])] = find(idx[b])

    clusters = {}
    for i in range(len(feats)):
        clusters.setdefault(find(i), []).append(feats[i])

    out = []
    for members in clusters.values():
        pts = [m["geometry"]["coordinates"] for m in members]
        lon = sum(p[0] for p in pts) / len(pts)
        lat = sum(p[1] for p in pts) / len(pts)
        # prefer the plain name (without 'Interchange') as the label
        label = sorted((m["properties"]["name"] for m in members), key=lambda n: (n.lower().endswith("interchange"), len(n)))[0]
        label = re.sub(r"\s+Interchange$", "", label)
        cats = sorted({m["properties"]["rail_category"] for m in members})
        p = dict(members[0]["properties"])
        p.update({
            "id": "+".join(m["properties"]["id"].split("/")[-1] for m in members) if len(members) > 1 else p["id"],
            "name": label,
            "rail_category": cats[0] if len(cats) == 1 else "+".join(cats),
            "grnd_level": "/".join(sorted({m["properties"]["grnd_level"] for m in members})),
            "merged_from": len(members),
        })
        out.append({"type": "Feature", "properties": p,
                    "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]}})
    return out


def build(raw, dedupe=True, dedupe_radius=500.0, merge_cross_type=False):
    feats = []
    for i, f in enumerate(raw["features"]):
        p = f.get("properties", {})
        rtype = str(p.get("RAIL_TYPE", "")).strip().upper()
        if rtype not in ("MRT", "LRT"):
            continue
        c = geom_centroid(f["geometry"])
        if c is None:
            continue
        feats.append({"type": "Feature", "properties": {
            "id": f"MP25_RAIL_STN/{p.get('OBJECTID', i)}",
            "city": "singapore",
            "rail_category": rtype.lower(),
            "name": str(p.get("NAME", "")).strip().title(),
            "grnd_level": p.get("GRND_LEVEL", ""),
            "source": "URA Master Plan 2025 Rail Station Layer"},
            "geometry": {"type": "Point", "coordinates": [round(c[0], 7), round(c[1], 7)]}})

    if dedupe:
        feats = dedupe_stations(feats, dedupe_radius, merge_cross_type)
    feats.sort(key=lambda f: (f["properties"]["rail_category"], f["properties"]["name"]))
    return {"type": "FeatureCollection", "features": feats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default="singapore_mrt_lrt.geojson")
    ap.add_argument("--from-file", help="use a locally saved copy of the dataset instead of downloading")
    ap.add_argument("--dedupe-radius", type=float, default=500.0,
                    help="metres; same-name polygons closer than this are merged (default 500)")
    ap.add_argument("--no-dedupe", action="store_true", help="keep one point per outline polygon")
    ap.add_argument("--merge-cross-type", action="store_true",
                    help="also merge an MRT and LRT station of the same name (e.g. Punggol, Choa Chu Kang)")
    ap.add_argument("--api-key", help="optional data.gov.sg API key")
    a = ap.parse_args()

    raw = json.load(open(a.from_file, encoding="utf-8")) if a.from_file else download(a.api_key)
    gj = build(raw, not a.no_dedupe, a.dedupe_radius, a.merge_cross_type)
    json.dump(gj, open(a.output, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = {}
    for f in gj["features"]:
        n[f["properties"]["rail_category"]] = n.get(f["properties"]["rail_category"], 0) + 1
    print(f"Wrote {len(gj['features'])} stations to {a.output}: {n}")
    odd = [f["properties"]["name"] for f in gj["features"] if CODE_RE.match(f["properties"]["name"])]
    if odd:
        print("Warning: placeholder names (probably planned stations):", ", ".join(odd))


if __name__ == "__main__":
    main()
