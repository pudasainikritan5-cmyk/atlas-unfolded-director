import colorsys, json, math, os, requests
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image, ImageDraw

CACHE_DIR = os.environ.get("ATLAS_CACHE", "/content/atlas_cache" if os.path.isdir("/content") else os.path.join(os.getcwd(), "atlas_cache"))
def _cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)
    return CACHE_DIR
NE_COUNTRIES_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
NE_DISPUTED_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_disputed_areas.geojson"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

def ll2px(lon, lat, z, tx0, ty0):
    n = (2 ** z) * 256
    lr = math.radians(max(-85.05, min(85.05, lat)))
    return (lon + 180.0) / 360.0 * n - tx0 * 256, (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n - ty0 * 256

def choose_optimal_zoom(bbox_ll, target_w_px=1080, fill_ratio=0.80, max_upscale=1.3):
    # Pick integer tile zoom z so the map is NEVER upscaled > max_upscale (F11).
    min_lo, min_la, max_lo, max_la = bbox_ll
    dlon = max(0.01, max_lo - min_lo)
    desired_px = target_w_px * fill_ratio / max_upscale
    for z in range(1, 14):
        world_px = (2 ** z) * 256
        span_px = (dlon / 360.0) * world_px
        if span_px >= desired_px:
            return z
    return 10

def tiles_for_bbox(bbox_ll, z, pad=1):
    min_lo, min_la, max_lo, max_la = bbox_ll
    n = 2 ** z
    def xy(lo, la):
        lr = math.radians(max(-85.05, min(85.05, la)))
        return int((lo + 180.0) / 360.0 * n), int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)
    x0, y0 = xy(min_lo, max_la)
    x1, y1 = xy(max_lo, min_la)
    return max(0, x0 - pad), min(n - 1, x1 + pad), max(0, y0 - pad), min(n - 1, y1 + pad)

def fetch_basemap(z, tx0, tx1, ty0, ty1):
    tdir = os.path.join(_cache_dir(), f"esri_z{z}")
    os.makedirs(tdir, exist_ok=True)
    def get_one(xy):
        tx, ty = xy
        cp = os.path.join(tdir, f"{tx}_{ty}.jpg")
        if not os.path.exists(cp):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx}"
            data = requests.get(url, timeout=20).content
            with open(cp, "wb") as f:
                f.write(data)
        return tx, ty, np.array(Image.open(cp).convert("RGB"))
    bh, bw = (ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256
    rgb = np.zeros((bh, bw, 3), dtype=np.uint8)
    with ThreadPoolExecutor(16) as ex:
        for tx, ty, im in ex.map(get_one, [(x, y) for x in range(tx0, tx1 + 1) for y in range(ty0, ty1 + 1)]):
            rgb[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def load_natural_earth():
    cp = os.path.join(_cache_dir(), "ne_10m_countries.geojson")
    if not os.path.exists(cp):
        with open(cp, "wb") as f:
            f.write(requests.get(NE_COUNTRIES_URL, timeout=45).content)
    with open(cp, "r", encoding="utf-8") as f:
        return json.load(f)

def load_disputed_areas():
    cp = os.path.join(_cache_dir(), "ne_10m_disputed.geojson")
    if not os.path.exists(cp):
        try:
            r = requests.get(NE_DISPUTED_URL, timeout=30)
            if r.status_code == 200:
                with open(cp, "wb") as f:
                    f.write(r.content)
        except Exception:
            return None
    if os.path.exists(cp):
        with open(cp, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def find_disputed_feature(disputed_json, name_query):
    if not disputed_json:
        return None
    q = name_query.lower()
    for feat in disputed_json.get("features", []):
        props = " ".join(str(v) for v in feat.get("properties", {}).values()).lower()
        if q in props:
            return feat
    return None

def fetch_osm_boundary(name):
    cp = os.path.join(_cache_dir(), f"osm_{name.lower().replace(' ', '_')}.json")
    if os.path.exists(cp):
        with open(cp, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        q = f'[out:json][timeout:20];relation["name"="{name}"]["boundary"="administrative"];out geom;'
        r = requests.post(OVERPASS_URL, data={"data": q}, timeout=25)
        if r.status_code == 200:
            data = r.json()
            if data.get("elements"):
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                return data
    except Exception:
        pass
    return None

def feature_bbox_ll(geom):
    rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
    pts = [pt for r in rings for pt in r]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return (min(lons), min(lats), max(lons), max(lats))

def build_flag_asset(base_bgr, geom, flag_rgb, z, tx0, ty0, is_small_flag=False):
    rings_ll = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
    rings_px = [np.array([ll2px(lo, la, z, tx0, ty0) for lo, la in r], dtype=np.float32) for r in rings_ll]
    main_px = max(rings_px, key=len)
    sd = np.sqrt(np.sum(np.diff(main_px, axis=0) ** 2, axis=1))
    cd = np.concatenate([[0.0], np.cumsum(sd)])
    bh_tot, bw_tot = base_bgr.shape[:2]
    mask_full = np.zeros((bh_tot, bw_tot), dtype=np.uint8)
    for rp in rings_px:
        cv2.fillPoly(mask_full, [np.round(rp).astype(np.int32)], 255)
    x0, y0, bw, bh = cv2.boundingRect(mask_full)
    mask_roi = mask_full[y0:y0 + bh, x0:x0 + bw] > 0

    fbgr = cv2.cvtColor(flag_rgb, cv2.COLOR_RGB2BGR)
    fh, fw = fbgr.shape[:2]
    src_aspect = fw / float(max(1, fh))

    # Task 3: use 'contain' fit for small flags so emblems stay recognizable; 'cover' fit for large regions
    sc = min(bw / fw, bh / fh) if is_small_flag else max(bw / fw, bh / fh)
    nw, nh = max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))
    fres = cv2.resize(fbgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    fit_aspect = nw / float(max(1, nh))
    aspect_drift = abs(fit_aspect - src_aspect) / max(1e-6, src_aspect)

    canvas = np.zeros((bh, bw, 3), dtype=np.uint8)
    if is_small_flag:
        ox, oy = (bw - nw) // 2, (bh - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = fres
    else:
        ox, oy = (nw - bw) // 2, (nh - bh) // 2
        canvas = fres[oy:oy + bh, ox:ox + bw]

    # Blend 88% flag + 12% satellite during reveal (Task 3)
    sat_roi = base_bgr[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
    bl = np.clip(0.88 * canvas.astype(np.float32) + 0.12 * sat_roi, 0, 255)

    # Auto-clamp HSL lightness into 35-65% and saturation <=85% (A5/F6)
    def measure_ls(arr):
        samp = arr[mask_roi][::max(1, int(mask_roi.sum() // 800))]
        hls = np.array([colorsys.rgb_to_hls(*(px[::-1] / 255.0)) for px in samp])
        return float(hls[:, 1].mean() * 100), float(hls[:, 2].mean() * 100)

    ml, ms = measure_ls(bl)
    for _ in range(3):
        if ml < 35:
            bl = np.clip(bl * (44.0 / max(ml, 1.0)), 0, 255)
        elif ml > 65:
            bl = np.clip(bl * (56.0 / ml), 0, 255)
        if ms > 85:
            hsv = cv2.cvtColor(bl.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] *= 0.78
            bl = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        ml, ms = measure_ls(bl)

    # Badge (>=110 px wide, natural shape, white border)
    fb_p = Image.fromarray(flag_rgb).resize((120, max(1, int(120 * fh / fw))), Image.LANCZOS).convert("RGBA")
    bdg = Image.new("RGBA", (fb_p.width + 10, fb_p.height + 10), (0, 0, 0, 0))
    ImageDraw.Draw(bdg).rounded_rectangle([0, 0, bdg.width - 1, bdg.height - 1], radius=8, fill=(255, 255, 255, 255))
    bdg.paste(fb_p, (5, 5))

    return {
        "px": main_px, "sd": sd, "cd": cd, "tot": float(cd[-1]),
        "roi": (x0, y0, bw, bh), "mask_roi": mask_roi, "blended_roi": bl.astype(np.uint8),
        "bbox_ll": feature_bbox_ll(geom), "bdg": bdg,
        "L": round(ml, 1), "S": round(ms, 1),
        "src_aspect": round(src_aspect, 3), "fit_aspect": round(fit_aspect, 3),
        "aspect_drift": round(aspect_drift, 4), "aspect_ok": aspect_drift < 0.08,
        "approximate": False,
    }

def prepare_country_asset(ne_json, base_bgr, iso_a3, iso2, z, tx0, ty0):
    feat = next(f for f in ne_json["features"] if f["properties"].get("ADM0_A3") == iso_a3)
    fcp = os.path.join(_cache_dir(), f"flag_{iso2}.png")
    if not os.path.exists(fcp):
        with open(fcp, "wb") as f:
            f.write(requests.get(f"https://flagcdn.com/w640/{iso2}.png", timeout=20).content)
    flag_rgb = np.array(Image.open(fcp).convert("RGB"))
    return build_flag_asset(base_bgr, feat["geometry"], flag_rgb, z, tx0, ty0, is_small_flag=False)
