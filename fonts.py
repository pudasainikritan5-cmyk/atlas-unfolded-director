import glob, os, requests
from PIL import ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "fonts")
FONT_URLS = [
    ("Poppins-Bold.ttf", "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Bold.ttf"),
    ("Montserrat-Bold.ttf", "https://github.com/google/fonts/raw/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf"),
]

def find_bold_font(try_download=True):
    os.makedirs(FONT_DIR, exist_ok=True)
    for fname, url in FONT_URLS:
        fp = os.path.join(FONT_DIR, fname)
        if os.path.exists(fp) and os.path.getsize(fp) > 20000:
            return fp
        if try_download:
            try:
                r = requests.get(url, timeout=8)
                if r.status_code == 200 and len(r.content) > 20000:
                    with open(fp, "wb") as f:
                        f.write(r.content)
                    return fp
            except Exception:
                pass
    cands = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ] + sorted(glob.glob("/usr/share/fonts/**/*Bold*.ttf", recursive=True))
    for p in cands:
        if os.path.exists(p):
            return p
    return None

def load_fonts(scale=1.0, try_download=True):
    fp = find_bold_font(try_download=try_download)
    def mk(sz_1080):
        # Guarantee >=28 px at 1080 width (F10)
        s = max(14, int(round(max(28, sz_1080) * scale)))
        return ImageFont.truetype(fp, s) if fp else ImageFont.load_default()
    return {
        "path": fp or "default",
        "name": os.path.basename(fp) if fp else "default",
        "pill": mk(34),
        "label": mk(30),
        "stat": mk(42),
        "ticker": mk(32),
        "cta": mk(36),
        "stamp": mk(40),
        "cap": mk(54),
        "sizes_1080": {"pill": 34, "label": 30, "stat": 42, "ticker": 32, "cta": 36, "stamp": 40, "cap": 54},
    }
