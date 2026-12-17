import math
import cv2, numpy as np
from PIL import Image, ImageDraw

def ease_io(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)

def ease_out(u):
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3

def overshoot(u):
    if u <= 0: return 0.0
    if u >= 1: return 1.0
    return (0.6 + 0.5 * (u / 0.55)) if u < 0.55 else (1.1 - 0.1 * ((u - 0.55) / 0.45))

def spring_bounce(u):
    if u <= 0: return 0.0
    if u >= 1: return 1.0
    return 1.0 - math.exp(-7.0 * u) * math.cos(11.0 * u)

def stroke_subpath(px, sd, cd, tot, progress):
    d = max(0.0, min(1.0, progress)) * tot
    idx = max(0, int(np.searchsorted(cd, d, side="right")) - 1)
    pts = px[:idx + 1].tolist()
    if idx < len(px) - 1 and sd[idx] > 0:
        f = (d - cd[idx]) / sd[idx]
        pts.append([px[idx, 0] + f * (px[idx + 1, 0] - px[idx, 0]),
                    px[idx, 1] + f * (px[idx + 1, 1] - px[idx, 1])])
    return np.array(pts, dtype=np.float32)

def draw_comet_border(frame, pts_scr, progress, color=(180, 243, 255), thickness=4, dashed=False):
    ps = np.round(pts_scr).astype(np.int32)
    if dashed:
        for i in range(0, len(ps) - 1, 2):
            cv2.line(frame, tuple(ps[i]), tuple(ps[i + 1]), (8, 12, 20), thickness + 5, cv2.LINE_AA)
            cv2.line(frame, tuple(ps[i]), tuple(ps[i + 1]), color, thickness, cv2.LINE_AA)
    else:
        poly = ps.reshape((-1, 1, 2))
        cv2.polylines(frame, [poly], False, (8, 12, 20), thickness + 6, cv2.LINE_AA)
        cv2.polylines(frame, [poly], False, color, thickness, cv2.LINE_AA)
    if 0.0 < progress < 0.99:
        tx, ty = int(ps[-1, 0]), int(ps[-1, 1])
        cv2.circle(frame, (tx, ty), 20, (7, 193, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 9, (255, 255, 255), -1, cv2.LINE_AA)

def draw_neon_ripple(frame, center_xy, t, color=(7, 193, 255)):
    bx, by = int(round(center_xy[0])), int(round(center_xy[1]))
    for k in range(3):
        phase = (t * 1.1 + k * 0.33) % 1.0
        rr = int(22 + 92 * phase)
        cv2.circle(frame, (bx, by), rr, color, max(1, int(5 * (1.0 - phase))), cv2.LINE_AA)
    cv2.circle(frame, (bx, by), 12, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), 16, color, 3, cv2.LINE_AA)

def draw_measuring_line(frame, dr, p0, p1, label_text, progress, font, sc_ui=1.0):
    p = ease_out(progress)
    if p <= 0:
        return None
    x1 = p0[0] + (p1[0] - p0[0]) * p
    y1 = p0[1] + (p1[1] - p0[1]) * p
    cv2.line(frame, (int(p0[0]), int(p0[1])), (int(x1), int(y1)), (8, 12, 20), int(10 * sc_ui), cv2.LINE_AA)
    cv2.line(frame, (int(p0[0]), int(p0[1])), (int(x1), int(y1)), (7, 193, 255), int(4 * sc_ui), cv2.LINE_AA)
    cv2.circle(frame, (int(p0[0]), int(p0[1])), int(9 * sc_ui), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (int(x1), int(y1)), int(9 * sc_ui), (255, 255, 255), -1, cv2.LINE_AA)
    mx, my = int((p0[0] + x1) / 2), int((p0[1] + y1) / 2 - 28 * sc_ui)
    bb = dr.textbbox((0, 0), label_text, font=font)
    pw, ph = bb[2] - bb[0] + int(30 * sc_ui), bb[3] - bb[1] + int(16 * sc_ui)
    box = (mx - pw // 2, my - ph // 2, mx + pw // 2, my + ph // 2)
    dr.rounded_rectangle(box, radius=ph // 2, fill=(12, 17, 28, 238), outline=(7, 193, 255, 255), width=max(2, int(3 * sc_ui)))
    dr.text((mx, my), label_text, font=font, fill=(255, 255, 255, 255), anchor="mm")
    return box

def draw_stat_card(dr, center_xy, value_text, sub_text, progress, font_val, font_sub, sc_ui=1.0):
    s = spring_bounce(progress)
    if s <= 0.05:
        return None
    w, h = int(260 * s * sc_ui), int(112 * s * sc_ui)
    cx, cy = int(center_xy[0]), int(center_xy[1])
    box = (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)
    dr.rounded_rectangle(box, radius=int(20 * sc_ui), fill=(12, 17, 28, 240), outline=(255, 193, 7, 255), width=max(2, int(4 * sc_ui)))
    if s > 0.65:
        dr.text((cx, cy - int(16 * sc_ui)), value_text, font=font_val, fill=(255, 193, 7, 255), anchor="mm")
        if sub_text:
            dr.text((cx, cy + int(28 * sc_ui)), sub_text, font=font_sub, fill=(255, 255, 255, 255), anchor="mm")
    return box

def draw_year_ticker(dr, W, y, year_text, font, sc_ui=1.0):
    bb = dr.textbbox((0, 0), year_text, font=font)
    pw, ph = bb[2] - bb[0] + int(42 * sc_ui), bb[3] - bb[1] + int(18 * sc_ui)
    box = (W - pw - int(64 * sc_ui), y - ph // 2, W - int(64 * sc_ui), y + ph // 2)
    dr.rounded_rectangle(box, radius=ph // 2, fill=(14, 19, 32, 238), outline=(56, 189, 248, 255), width=max(2, int(3 * sc_ui)))
    dr.text(((box[0] + box[2]) // 2, y), year_text, font=font, fill=(56, 189, 248, 255), anchor="mm")
    return box

def draw_typed_tag(dr, center_xy, text, progress, font, ok=True, sc_ui=1.0):
    n = max(1, int(round(len(text) * max(0.0, min(1.0, progress)))))
    shown = text[:n]
    sym = "✓ " if ok else "✕ "
    col = (34, 197, 94, 255) if ok else (239, 68, 68, 255)
    full = sym + shown
    bb = dr.textbbox((0, 0), sym + text, font=font)
    pw, ph = bb[2] - bb[0] + int(36 * sc_ui), bb[3] - bb[1] + int(20 * sc_ui)
    cx, cy = int(center_xy[0]), int(center_xy[1])
    box = (cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2)
    dr.rounded_rectangle(box, radius=int(14 * sc_ui), fill=(12, 17, 28, 238), outline=col, width=max(2, int(4 * sc_ui)))
    dr.text((cx, cy), full, font=font, fill=(255, 255, 255, 255), anchor="mm")
    return box

def draw_crossed_tile(dr, center_xy, label_text, progress, font, sc_ui=1.0):
    s = overshoot(progress)
    if s <= 0.05:
        return None
    w, h = int(200 * s * sc_ui), int(92 * s * sc_ui)
    cx, cy = int(center_xy[0]), int(center_xy[1])
    box = (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)
    dr.rounded_rectangle(box, radius=int(16 * sc_ui), fill=(28, 12, 14, 235), outline=(239, 68, 68, 255), width=max(2, int(4 * sc_ui)))
    if s > 0.6:
        dr.text((cx, cy), label_text, font=font, fill=(255, 255, 255, 255), anchor="mm")
        dr.line([box[0] + 12, box[1] + 12, box[2] - 12, box[3] - 12], fill=(239, 68, 68, 220), width=max(3, int(6 * sc_ui)))
        dr.line([box[0] + 12, box[3] - 12, box[2] - 12, box[1] + 12], fill=(239, 68, 68, 220), width=max(3, int(6 * sc_ui)))
    return box

def draw_stamp(ov, center_xy, text, progress, font, sc_ui=1.0):
    if progress <= 0:
        return None
    sc = 1.6 - 0.6 * ease_out(min(1.0, progress / 0.22))
    tmp = Image.new("RGBA", (int(340 * sc_ui), int(120 * sc_ui)), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    td.rounded_rectangle([8, 8, tmp.width - 8, tmp.height - 8], radius=14, outline=(239, 68, 68, 240), width=max(3, int(6 * sc_ui)))
    td.text((tmp.width // 2, tmp.height // 2), text, font=font, fill=(239, 68, 68, 240), anchor="mm")
    rot = tmp.rotate(-12, expand=True, resample=Image.BICUBIC)
    rs = rot.resize((max(1, int(rot.width * sc)), max(1, int(rot.height * sc))), Image.LANCZOS)
    x, y = int(center_xy[0] - rs.width // 2), int(center_xy[1] - rs.height // 2)
    ov.alpha_composite(rs, (x, y))
    return (x, y, x + rs.width, y + rs.height)

def quadratic_arc(p0, p1, bend=0.22, steps=60):
    mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ctrl = (mx - dy * bend, my + dx * bend)
    ts = np.linspace(0.0, 1.0, steps)
    return np.column_stack([
        (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * ctrl[0] + ts ** 2 * p1[0],
        (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * ctrl[1] + ts ** 2 * p1[1],
    ]).astype(np.float32)

def draw_vehicle_icon(frame, tip, prev, kind="plane", color=(7, 193, 255)):
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    ca, sa = math.cos(ang), math.sin(ang)
    rot = lambda x, y: (int(round(tip[0] + x * ca - y * sa)), int(round(tip[1] + x * sa + y * ca)))
    if kind == "plane":
        poly = [rot(24, 0), rot(-8, 18), rot(-2, 5), rot(-18, 8), rot(-14, 0), rot(-18, -8), rot(-2, -5), rot(-8, -18)]
    elif kind == "ship":
        poly = [rot(24, 0), rot(10, 11), rot(-20, 11), rot(-20, -11), rot(10, -11)]
    else:
        poly = [rot(20, -9), rot(20, 9), rot(-20, 9), rot(-20, -9)]
    p_arr = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(frame, [p_arr], color, cv2.LINE_AA)
    cv2.polylines(frame, [p_arr], True, (255, 255, 255), 2, cv2.LINE_AA)
