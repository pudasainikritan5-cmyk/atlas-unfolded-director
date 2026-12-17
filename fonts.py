import glob, os
from PIL import ImageFont

def find_bold_font():
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ] + sorted(glob.glob("/usr/share/fonts/**/*Bold*.ttf", recursive=True))
    for p in cands:
        if os.path.exists(p):
            return p
    return None

def load_fonts(scale=1.0):
    fp = find_bold_font()
    def mk(sz):
        s = max(14, int(round(sz * scale)))
        return ImageFont.truetype(fp, s) if fp else ImageFont.load_default()
    return {
        "path": fp or "default",
        "pill": mk(34),
        "label": mk(30),
        "stat": mk(32),
        "cta": mk(36),
        "cap": mk(54),
    }
