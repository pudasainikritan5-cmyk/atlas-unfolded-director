import math
import cv2, numpy as np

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

def stroke_subpath(px, sd, cd, tot, progress):
    d = max(0.0, min(1.0, progress)) * tot
    idx = max(0, int(np.searchsorted(cd, d, side="right")) - 1)
    pts = px[:idx + 1].tolist()
    if idx < len(px) - 1 and sd[idx] > 0:
        f = (d - cd[idx]) / sd[idx]
        pts.append([px[idx, 0] + f * (px[idx + 1, 0] - px[idx, 0]),
                    px[idx, 1] + f * (px[idx + 1, 1] - px[idx, 1])])
    return np.array(pts, dtype=np.float32)

def draw_comet_border(frame, pts_scr, progress, color=(180, 243, 255), thickness=4):
    ps = np.round(pts_scr).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [ps], False, (8, 12, 20), thickness + 6, cv2.LINE_AA)
    cv2.polylines(frame, [ps], False, color, thickness, cv2.LINE_AA)
    if 0.0 < progress < 0.99:
        tx, ty = int(ps[-1, 0, 0]), int(ps[-1, 0, 1])
        cv2.circle(frame, (tx, ty), 20, (7, 193, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 9, (255, 255, 255), -1, cv2.LINE_AA)

def quadratic_arc(p0, p1, bend=0.22, steps=60):
    mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ctrl = (mx - dy * bend, my + dx * bend)
    ts = np.linspace(0.0, 1.0, steps)
    xs = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * ctrl[0] + ts ** 2 * p1[0]
    ys = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * ctrl[1] + ts ** 2 * p1[1]
    return np.column_stack([xs, ys]).astype(np.float32)

def draw_vehicle_icon(frame, tip, prev, kind="plane", color=(7, 193, 255)):
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    ca, sa = math.cos(ang), math.sin(ang)
    def rot(x, y):
        return (int(round(tip[0] + x * ca - y * sa)), int(round(tip[1] + x * sa + y * ca)))
    if kind == "plane":
        poly = [rot(24, 0), rot(-8, 18), rot(-2, 5), rot(-18, 8), rot(-14, 0), rot(-18, -8), rot(-2, -5), rot(-8, -18)]
    elif kind == "ship":
        poly = [rot(24, 0), rot(10, 11), rot(-20, 11), rot(-20, -11), rot(10, -11)]
    else:
        poly = [rot(20, -9), rot(20, 9), rot(-20, 9), rot(-20, -9)]
    p_arr = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(frame, [p_arr], color, cv2.LINE_AA)
    cv2.polylines(frame, [p_arr], True, (255, 255, 255), 2, cv2.LINE_AA)

def draw_radar_ring(frame, center_xy, t, color=(7, 193, 255)):
    bx, by = int(round(center_xy[0])), int(round(center_xy[1]))
    rr = int(32 + 28 * ((t * 1.6) % 1.0))
    cv2.circle(frame, (bx, by), rr, color, 5, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), 13, color, -1, cv2.LINE_AA)
