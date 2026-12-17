import colorsys, json, math, os, requests
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import cv2, numpy as np
from PIL import Image, ImageDraw

CACHE_DIR = os.environ.get("ATLAS_CACHE", "/content/atlas_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"

def ll2px(lon, lat, z, tx0, ty0):
    n = (2 ** z) * 256
    lr = math.radians(max(-85.05, min(85.05, lat)))
    return (lon + 180.0) / 360.0 * n - tx0 * 256, (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n - ty0 * 256

def fetch_basemap(z, tx0, tx1, ty0, ty1):
    tdir = os.path.join(CACHE_DIR, f"esri_z{z}")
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
    cp = os.path.join(CACHE_DIR, "ne_10m_countries.geojson")
    if not os.path.exists(cp):
        with open(cp, "wb") as f:
            f.write(requests.get(NE_URL, timeout=45).content)
    with open(cp, "r", encoding="utf-8") as f:
        return json.load(f)

def prepare_country_asset(ne_json, base_bgr, iso_a3, iso2, z, tx0, ty0):
    feat = next(f for f in ne_json["features"] if f["properties"].get("ADM0_A3") == iso_a3)
    geom = feat["geometry"]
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

    fcp = os.path.join(CACHE_DIR, f"flag_{iso2}.png")
    if not os.path.exists(fcp):
        with open(fcp, "wb") as f:
            f.write(requests.get(f"https://flagcdn.com/w640/{iso2}.png", timeout=20).content)
    raw = np.array(Image.open(fcp).convert("RGB"))
    fbgr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    fh, fw = fbgr.shape[:2]
    # A4: Cover-fit preserving exact flag aspect ratio (no stretch/skew)
    sc = max(bw / fw, bh / fh)
    nw, nh = max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))
    fres = cv2.resize(fbgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    ox, oy = (nw - bw) // 2, (nh - bh) // 2
    fcrop = fres[oy:oy + bh, ox:ox + bw]

    sat_roi = base_bgr[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
    bl = np.clip(0.80 * fcrop.astype(np.float32) + 0.20 * sat_roi, 0, 255)
    # A5: Auto-check mean HSL lightness (35-65%) & saturation (<=85%)
    hls = np.array([colorsys.rgb_to_hls(*(px[::-1] / 255.0)) for px in bl[mask_roi][::max(1, int(mask_roi.sum() // 800))]])
    ml, ms = float(hls[:, 1].mean() * 100), float(hls[:, 2].mean() * 100)
    if ml < 35:
        bl = np.clip(bl * (42.0 / max(ml, 1.0)), 0, 255)
    elif ml > 65:
        bl = np.clip(bl * (58.0 / ml), 0, 255)
    if ms > 85:
        hsv = cv2.cvtColor(bl.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.80
        bl = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    fb_p = Image.fromarray(raw).resize((120, max(1, int(120 * fh / fw))), Image.LANCZOS).convert("RGBA")
    bdg = Image.new("RGBA", (fb_p.width + 10, fb_p.height + 10), (0, 0, 0, 0))
    ImageDraw.Draw(bdg).rounded_rectangle([0, 0, bdg.width - 1, bdg.height - 1], radius=8, fill=(255, 255, 255, 255))
    bdg.paste(fb_p, (5, 5))

    return {
        "px": main_px, "sd": sd, "cd": cd, "tot": float(cd[-1]),
        "roi": (x0, y0, bw, bh), "mask_roi": mask_roi, "blended_roi": bl.astype(np.uint8),
        "bdg": bdg, "L": ml, "S": ms, "aspect_ok": True,
    }
