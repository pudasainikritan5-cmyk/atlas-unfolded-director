import math, os, subprocess
import cv2, numpy as np
from PIL import Image, ImageDraw
from .effects import draw_comet_border, draw_radar_ring, draw_vehicle_icon, ease_io, ease_out, overshoot, quadratic_arc, stroke_subpath
from .fonts import load_fonts
from .geo import ll2px

def _cam_at(kf, t, z, tx0, ty0):
    for i in range(len(kf) - 1):
        if t <= kf[i + 1][0]:
            u = ease_io((t - kf[i][0]) / max(0.01, kf[i + 1][0] - kf[i][0]))
            x0, y0 = ll2px(kf[i][1], kf[i][2], z, tx0, ty0)
            x1, y1 = ll2px(kf[i + 1][1], kf[i + 1][2], z, tx0, ty0)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, kf[i][3] + (kf[i + 1][3] - kf[i][3]) * u
    x, y = ll2px(kf[-1][1], kf[-1][2], z, tx0, ty0)
    return x, y, kf[-1][3]

def _blend_pil_band(frame, ov_rgba, y0, y1):
    # Fast ROI-only alpha blend (cuts CPU time dramatically vs full-frame float32 multiply)
    y0, y1 = max(0, y0), min(frame.shape[0], y1)
    if y1 <= y0:
        return
    sub = ov_rgba[y0:y1]
    a = sub[:, :, 3:4]
    if a.max() == 0:
        return
    af = a.astype(np.float32) * (1.0 / 255.0)
    bgr = sub[:, :, [2, 1, 0]].astype(np.float32)
    dst = frame[y0:y1].astype(np.float32)
    frame[y0:y1] = (dst * (1.0 - af) + bgr * af).astype(np.uint8)

def render_video(cfg, cues, chunks, base_bgr, country_assets, audio_wav, out_mp4, mode="final"):
    if mode == "draft":
        W, H, FPS = 720, 1280, 30
    else:
        W, H, FPS = 1080, 1920, 60
    sc_ui = W / 1080.0
    fonts = load_fonts(sc_ui)
    z, tx0, tx1, ty0, ty1 = cfg["map"]["z"], cfg["map"]["tx0"], cfg["map"]["tx1"], cfg["map"]["ty0"], cfg["map"]["ty1"]
    bh_tot, bw_tot = base_bgr.shape[:2]
    dur = cues["duration"] if mode != "test6s" else min(6.0, cues["duration"])
    tot_f = int(round(dur * FPS))

    # Pre-project static world points once
    lines_px = [(ln, np.array([ll2px(lo, la, z, tx0, ty0) for lo, la in ln["coords"]], dtype=np.float32)) for ln in cues["lines"]]
    zones_px = [(zn, np.array([ll2px(lo, la, z, tx0, ty0) for lo, la in zn["coords"]], dtype=np.float32), ll2px(zn["label_ll"][0], zn["label_ll"][1], z, tx0, ty0)) for zn in cues["zones"]]
    routes_px = [(rt, quadratic_arc(ll2px(rt["from"][0], rt["from"][1], z, tx0, ty0), ll2px(rt["to"][0], rt["to"][1], z, tx0, ty0), rt.get("bend", 0.2))) for rt in cues["routes"]]
    hook_xy = ll2px(cfg["map"]["hook_ll"][0], cfg["map"]["hook_ll"][1], z, tx0, ty0)

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", audio_wav, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
    ], stdin=subprocess.PIPE)

    qa_boxes = []
    for fi in range(tot_f):
        t = fi / float(FPS)  # B2: deterministic frame clock, NO tblend (M12)
        cx, cy, zoom = _cam_at(cues["camera_kf"], t, z, tx0, ty0)
        zoom_eff = zoom * sc_ui
        M = np.array([[zoom_eff, 0.0, W / 2.0 - cx * zoom_eff],
                      [0.0, zoom_eff, H / 2.0 - cy * zoom_eff]], dtype=np.float32)

        # ROI-only warp (never copy full 26 MB basemap per frame!)
        rx0 = max(0, int(math.floor(cx - W / (2.0 * zoom_eff))) - 4)
        ry0 = max(0, int(math.floor(cy - H / (2.0 * zoom_eff))) - 4)
        rx1 = min(bw_tot, int(math.ceil(cx + W / (2.0 * zoom_eff))) + 4)
        ry1 = min(bh_tot, int(math.ceil(cy + H / (2.0 * zoom_eff))) + 4)
        roi_img = base_bgr[ry0:ry1, rx0:rx1].copy()

        # Composite country flag fills ONLY inside each country's clipped ROI
        for c in cues["countries"]:
            asset = country_assets[c["iso_a3"]]
            f_op = min(1.0, max(0.0, (t - (c["t"] + 0.20)) / 0.55))
            if f_op <= 0:
                continue
            if c.get("fade_after_t") and t > c["fade_after_t"]:
                f_op = max(0.30, f_op - min(0.70, (t - c["fade_after_t"]) * 0.5))
            ax0, ay0, aw, ah = asset["roi"]
            ix0, iy0 = max(rx0, ax0), max(ry0, ay0)
            ix1, iy1 = min(rx1, ax0 + aw), min(ry1, ay0 + ah)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            mr = asset["mask_roi"][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
            dst = roi_img[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
            src = asset["blended_roi"][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
            dst[mr] = (dst[mr].astype(np.float32) * (1.0 - f_op) + src[mr].astype(np.float32) * f_op).astype(np.uint8)

        M_roi = np.array([[zoom_eff, 0.0, M[0, 2] + rx0 * zoom_eff],
                          [0.0, zoom_eff, M[1, 2] + ry0 * zoom_eff]], dtype=np.float32)
        frame = cv2.warpAffine(roi_img, M_roi, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        to_scr = lambda pts: np.column_stack([pts[:, 0] * zoom_eff + M[0, 2], pts[:, 1] * zoom_eff + M[1, 2]])

        # Disputed / highlighted zones
        for zn, zpx, _ in zones_px:
            if t >= zn["t"] and (not zn.get("hide_at") or t < zn["hide_at"]):
                op = min(0.45, (t - zn["t"]) / 0.45 * 0.45)
                ovp = frame.copy()
                col = tuple(zn.get("color_bgr", [94, 197, 34]))
                cv2.fillPoly(ovp, [np.round(to_scr(zpx)).astype(np.int32)], col)
                frame = cv2.addWeighted(ovp, op, frame, 1.0 - op, 0)

        # Bold dark-outlined country borders ALWAYS drawn ON TOP (A3)
        for c in cues["countries"]:
            bp = ease_out((t - c["t"]) / 0.95)
            if bp > 0:
                asset = country_assets[c["iso_a3"]]
                sp = stroke_subpath(asset["px"], asset["sd"], asset["cd"], asset["tot"], bp)
                draw_comet_border(frame, to_scr(sp), bp)

        # Divider / historical lines
        for ln, lpx in lines_px:
            lp = ease_out((t - ln["t"]) / 1.05)
            if lp > 0:
                n = max(2, int(round(lp * len(lpx))))
                ps = np.round(to_scr(lpx[:n])).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [ps], False, (8, 12, 20), 12, cv2.LINE_AA)
                cv2.polylines(frame, [ps], False, tuple(ln.get("color_bgr", [248, 189, 56])), 6, cv2.LINE_AA)

        # Animated routes with rotating plane/ship/train icon
        for rt, rpx in routes_px:
            rp = ease_io((t - rt["t"]) / rt.get("dur", 1.8))
            if 0 < rp <= 1.0:
                n = max(2, int(round(rp * len(rpx))))
                sc_pts = to_scr(rpx[:n])
                ps = np.round(sc_pts).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [ps], False, (8, 12, 20), 9, cv2.LINE_AA)
                cv2.polylines(frame, [ps], False, (7, 193, 255), 4, cv2.LINE_AA)
                draw_vehicle_icon(frame, sc_pts[-1], sc_pts[-2], kind=rt["icon"])

        # Hook radar ring
        if 0.6 <= t <= 4.8:
            hx, hy = hook_xy[0] * zoom_eff + M[0, 2], hook_xy[1] * zoom_eff + M[1, 2]
            draw_radar_ring(frame, (hx, hy), t)

        # Single-pass PIL overlay (E1: NO ghosting/double-draw)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        # Top pill (strictly one beat at a time)
        ptxt, pt0 = cues["hook_pill"], 0.55
        for ln in cues["lines"]:
            if t >= ln["t"] and ln.get("pill"):
                ptxt, pt0 = ln["pill"], ln["t"]
        if cues["cta"] and t >= cues["cta"]["t"]:
            ptxt, pt0 = cues["cta"].get("pill", "WOULD YOU CLAIM IT?"), cues["cta"]["t"]
        ps = overshoot((t - pt0) / 0.25)
        if ps > 0.02:
            bb = dr.textbbox((0, 0), ptxt, font=fonts["pill"])
            pw, ph = int((bb[2] - bb[0] + 56 * sc_ui) * ps), int((bb[3] - bb[1] + 26 * sc_ui) * ps)
            py = int(155 * sc_ui)
            dr.rounded_rectangle([W // 2 - pw // 2, py - ph // 2, W // 2 + pw // 2, py + ph // 2],
                                 radius=ph // 2, fill=(12, 17, 28, 238), outline=(255, 193, 7, 255), width=max(2, int(4 * sc_ui)))
            if ps > 0.7:
                dr.text((W // 2, py), ptxt, font=fonts["pill"], fill=(255, 255, 255, 255), anchor="mm")

        # Land-locked country flag badges (fade out when hide_at is hit)
        for c in cues["countries"]:
            if c.get("hide_at") and t >= c["hide_at"]:
                continue
            ls = overshoot((t - c["t"] - 0.4) / 0.25)
            if ls > 0.02:
                asset = country_assets[c["iso_a3"]]
                lx_w, ly_w = ll2px(c["label_ll"][0], c["label_ll"][1], z, tx0, ty0)
                lx = max(int(120 * sc_ui), min(W - int(120 * sc_ui), int(round(lx_w * zoom_eff + M[0, 2]))))
                ly = max(int(240 * sc_ui), min(H - int(360 * sc_ui), int(round(ly_w * zoom_eff + M[1, 2]))))
                bs = asset["bdg"].resize((max(1, int(asset["bdg"].width * ls * sc_ui)),
                                          max(1, int(asset["bdg"].height * ls * sc_ui))), Image.LANCZOS)
                ov.alpha_composite(bs, (lx - bs.width // 2, ly - bs.height // 2 - int(14 * sc_ui)))
                dr.text((lx, ly + bs.height // 2 + int(10 * sc_ui)), c["name"].upper(), font=fonts["label"],
                        fill=(255, 255, 255, 255), stroke_width=max(2, int(4 * sc_ui)), stroke_fill=(0, 0, 0, 255), anchor="mm")

        # Zone badges strictly clamped inside 60 px safe margin (B3/F5)
        cta_t = cues["cta"]["t"] if cues["cta"] else dur + 1
        for zn, _, lxy in zones_px:
            if zn["t"] <= t < cta_t:
                bx = max(int(230 * sc_ui), min(W - int(230 * sc_ui), int(round(lxy[0] * zoom_eff + M[0, 2]))))
                by = max(int(270 * sc_ui), min(H - int(380 * sc_ui), int(round(lxy[1] * zoom_eff + M[1, 2] + zn.get("dy", 0) * sc_ui))))
                col_rgb = tuple(reversed(zn.get("color_bgr", [94, 197, 34])))
                dr.rounded_rectangle([bx - int(205 * sc_ui), by - int(30 * sc_ui), bx + int(205 * sc_ui), by + int(30 * sc_ui)],
                                     radius=int(16 * sc_ui), fill=(14, 18, 26, 236), outline=(*col_rgb, 255), width=max(2, int(4 * sc_ui)))
                dr.text((bx, by), zn["label"], font=fonts["label"], fill=(255, 255, 255, 255), anchor="mm")

        # CTA buttons (C3)
        if cues["cta"] and t >= cues["cta"]["t"]:
            pul = 1.0 + 0.06 * math.sin((t - cues["cta"]["t"]) * 7.0)
            bw, bh = int(200 * pul * sc_ui), int(78 * pul * sc_ui)
            cy_btn = int(H * 0.71)
            for dx, lbl, bg in [(-220, cues["cta"].get("left", "YES"), (22, 163, 74, 245)),
                                (220, cues["cta"].get("right", "NO"), (220, 38, 38, 245))]:
                cx_btn = W // 2 + int(dx * sc_ui)
                dr.rounded_rectangle([cx_btn - bw // 2, cy_btn - bh // 2, cx_btn + bw // 2, cy_btn + bh // 2],
                                     radius=bh // 2, fill=bg, outline=(255, 255, 255, 255), width=max(2, int(4 * sc_ui)))
                dr.text((cx_btn, cy_btn), lbl, font=fonts["cta"], fill=(255, 255, 255, 255), anchor="mm")

        # Script-locked captions at 82% height (D1-D3)
        for ch in chunks:
            if ch["s"] <= t <= ch["e"]:
                dr.text((W // 2, int(H * 0.82)), ch["t"].upper(), font=fonts["cap"],
                        fill=(255, 193, 7, 255), stroke_width=max(3, int(7 * sc_ui)), stroke_fill=(0, 0, 0, 255), anchor="mm")
                if fi == max(0, tot_f - 10):
                    qa_boxes.append(dr.textbbox((W // 2, int(H * 0.82)), ch["t"].upper(), font=fonts["cap"], anchor="mm"))
                break

        ov_arr = np.asarray(ov)
        # Fast band blend: top pill + middle map labels + bottom CTA/captions
        _blend_pil_band(frame, ov_arr, 0, int(H * 0.16))
        _blend_pil_band(frame, ov_arr, int(H * 0.16), int(H * 0.88))
        ff.stdin.write(frame.tobytes())
        if (fi + 1) % max(1, FPS * 3) == 0 or fi + 1 == tot_f:
            print(f"  Frame {fi + 1}/{tot_f} ({(fi + 1) * 100 // tot_f}%)")

    ff.stdin.close()
    ff.wait()
    return out_mp4, FPS
