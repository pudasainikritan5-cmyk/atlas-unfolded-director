import math, subprocess
import cv2, numpy as np
from PIL import Image, ImageDraw
from effects import (draw_comet_border, draw_crossed_tile, draw_measuring_line,
                     draw_neon_ripple, draw_stamp, draw_stat_card,
                     draw_typed_tag, draw_vehicle_icon, draw_year_ticker,
                     ease_io, ease_out, overshoot, quadratic_arc, stroke_subpath)
from fonts import load_fonts
from geo import ll2px

def _cam_at(kf, t, z, tx0, ty0, smooth=True):
    for i in range(len(kf) - 1):
        if t <= kf[i + 1][0]:
            u = (t - kf[i][0]) / max(0.01, kf[i + 1][0] - kf[i][0])
            if smooth:
                u = ease_io(u)
            x0, y0 = ll2px(kf[i][1], kf[i][2], z, tx0, ty0)
            x1, y1 = ll2px(kf[i + 1][1], kf[i + 1][2], z, tx0, ty0)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, kf[i][3] + (kf[i + 1][3] - kf[i][3]) * u
    x, y = ll2px(kf[-1][1], kf[-1][2], z, tx0, ty0)
    return x, y, kf[-1][3]

def _blend_band(frame, ov_arr, y0, y1):
    y0, y1 = max(0, y0), min(frame.shape[0], y1)
    if y1 <= y0:
        return
    sub = ov_arr[y0:y1]
    a = sub[:, :, 3:4]
    if a.max() == 0:
        return
    af = a.astype(np.float32) * (1.0 / 255.0)
    bgr = sub[:, :, [2, 1, 0]].astype(np.float32)
    dst = frame[y0:y1].astype(np.float32)
    frame[y0:y1] = (dst * (1.0 - af) + bgr * af).astype(np.uint8)

def _clamp_box(x, y, half_w, half_h, W, max_y, margin):
    cx = max(margin + half_w, min(W - margin - half_w, int(round(x))))
    cy = max(margin + half_h, min(max_y - half_h, int(round(y))))
    return cx, cy

def render_video(cfg, cues, chunks, base_bgr, country_assets, audio_wav, out_mp4, mode="final", try_download_fonts=True):
    W, H, FPS = (720, 1280, 30) if mode == "draft" else (1080, 1920, 60)
    sc_ui = W / 1080.0
    margin = int(round(60 * sc_ui))
    cap_band_top = int(round(H * 0.74))  # Task 6: badges/labels ALWAYS above 74% height!
    cap_y = int(round(H * 0.83))         # Captions strictly inside 78-88% band
    fonts = load_fonts(sc_ui, try_download=try_download_fonts)

    z, tx0, ty0 = cfg["map"]["z"], cfg["map"]["tx0"], cfg["map"]["ty0"]
    bh_tot, bw_tot = base_bgr.shape[:2]
    dur = min(6.0, cues["duration"]) if mode == "test6s" else cues["duration"]
    tot_f = max(2, int(round(dur * FPS)))

    lines_px = [(ln, np.array([ll2px(lo, la, z, tx0, ty0) for lo, la in ln["coords"]], dtype=np.float32)) for ln in cues["lines"]]
    zones_px = [(zn, np.array([ll2px(lo, la, z, tx0, ty0) for lo, la in zn["coords"]], dtype=np.float32),
                 ll2px(zn["label_ll"][0], zn["label_ll"][1], z, tx0, ty0)) for zn in cues["zones"]]
    routes_px = [(rt, quadratic_arc(ll2px(rt["from"][0], rt["from"][1], z, tx0, ty0),
                                    ll2px(rt["to"][0], rt["to"][1], z, tx0, ty0), rt.get("bend", 0.2))) for rt in cues["routes"]]
    hook_xy = ll2px(cfg["map"]["hook_ll"][0], cfg["map"]["hook_ll"][1], z, tx0, ty0)

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", audio_wav, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
    ], stdin=subprocess.PIPE)

    meta = {
        "mode": mode, "width": W, "height": H, "fps": FPS, "font_used": fonts["name"],
        "text_sizes_1080": fonts["sizes_1080"],
        "camera_log": [],
        "text_boxes": [],      # List of {"t": t, "cap": box, "ui": [boxes]}
        "label_frames": {},    # name -> count of visible frames
        "border_events": [],
        "max_upscale": 0.0,
        "approximate_shapes": [x.get("pill", x.get("label", "shape")) for x in (cues["lines"] + cues["zones"]) if x.get("approximate")],
    }
    for c in cues["countries"]:
        meta["border_events"].append({"name": c["name"], "t": c["t"], "iso_a3": c["iso_a3"]})
        meta["label_frames"][c["name"]] = 0
    for zn in cues["zones"]:
        meta["label_frames"][zn["label"]] = 0

    active_year = None
    for fi in range(tot_f):
        t = fi / float(FPS)
        cx, cy, zoom = _cam_at(
            cues["camera_kf"], t, z, tx0, ty0,
            smooth=not cues.get("camera_linear", False),
        )
        meta["camera_log"].append((round(t, 4), round(cx, 2), round(cy, 2), round(zoom, 4)))
        meta["max_upscale"] = max(meta["max_upscale"], zoom)  # relative to native 1080w tile scale
        zoom_eff = zoom * sc_ui
        M = np.array([[zoom_eff, 0.0, W / 2.0 - cx * zoom_eff],
                      [0.0, zoom_eff, H / 2.0 - cy * zoom_eff]], dtype=np.float32)

        rx0 = max(0, int(math.floor(cx - W / (2.0 * zoom_eff))) - 4)
        ry0 = max(0, int(math.floor(cy - H / (2.0 * zoom_eff))) - 4)
        rx1 = min(bw_tot, int(math.ceil(cx + W / (2.0 * zoom_eff))) + 4)
        ry1 = min(bh_tot, int(math.ceil(cy + H / (2.0 * zoom_eff))) + 4)
        roi_img = base_bgr[ry0:ry1, rx0:rx1].copy()

        # Task 3: Flag wipe at 88% during reveal, then drop to subtle 12% tint + outline (NO 30% wash!)
        for c in cues["countries"]:
            asset = country_assets[c["iso_a3"]]
            t_start = c["t"]
            if t < t_start + 0.15:
                continue
            wipe = min(1.0, (t - (t_start + 0.15)) / 0.70)
            post_t = c.get("post_tint_t", t_start + 2.6)
            if t > post_t:
                fade_to_tint = min(1.0, (t - post_t) / 0.55)
                f_op = (1.0 - fade_to_tint) * 1.0 + fade_to_tint * 0.12
            else:
                f_op = wipe
            ax0, ay0, aw, ah = asset["roi"]
            ix0, iy0 = max(rx0, ax0), max(ry0, ay0)
            ix1, iy1 = min(rx1, ax0 + aw), min(ry1, ay0 + ah)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            # Follow stroke progress left->right wipe inside country mask
            wipe_x = ax0 + int(aw * wipe)
            mr = asset["mask_roi"][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0].copy()
            if wipe < 0.99:
                col_mask = (np.arange(ix0, ix1) <= wipe_x)[None, :]
                mr = mr & col_mask
            if mr.any():
                dst = roi_img[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
                src = asset["blended_roi"][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
                dst[mr] = (dst[mr].astype(np.float32) * (1.0 - f_op) + src[mr].astype(np.float32) * f_op).astype(np.uint8)

        M_roi = np.array([[zoom_eff, 0.0, M[0, 2] + rx0 * zoom_eff],
                          [0.0, zoom_eff, M[1, 2] + ry0 * zoom_eff]], dtype=np.float32)
        frame = cv2.warpAffine(roi_img, M_roi, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        to_scr = lambda pts: np.column_stack([pts[:, 0] * zoom_eff + M[0, 2], pts[:, 1] * zoom_eff + M[1, 2]])

        # Zones (dashed if APPROXIMATE, Task 5)
        for zn, zpx, _ in zones_px:
            if t >= zn["t"] and (not zn.get("hide_at") or t < zn["hide_at"]):
                op = min(0.32, (t - zn["t"]) / 0.45 * 0.32)
                ovp = frame.copy()
                col = tuple(zn.get("color_bgr", [94, 197, 34]))
                sc_z = to_scr(zpx)
                cv2.fillPoly(ovp, [np.round(sc_z).astype(np.int32)], col)
                frame = cv2.addWeighted(ovp, op, frame, 1.0 - op, 0)
                if zn.get("approximate"):
                    closed = np.vstack([sc_z, sc_z[0]])
                    draw_comet_border(frame, closed, 1.0, color=col, thickness=3, dashed=True)

        # Borders ALWAYS drawn on top with comet head (A3)
        for c in cues["countries"]:
            bp = ease_out((t - c["t"]) / 0.95)
            if bp > 0:
                asset = country_assets[c["iso_a3"]]
                sp = stroke_subpath(asset["px"], asset["sd"], asset["cd"], asset["tot"], bp)
                draw_comet_border(frame, to_scr(sp), bp, dashed=False)

        # Historical/divider lines (dashed if approximate)
        for ln, lpx in lines_px:
            lp = ease_out((t - ln["t"]) / 1.05)
            if lp > 0:
                n = max(2, int(round(lp * len(lpx))))
                draw_comet_border(frame, to_scr(lpx[:n]), lp,
                                  color=tuple(ln.get("color_bgr", [248, 189, 56])),
                                  thickness=5, dashed=bool(ln.get("approximate")))

        # Routes
        for rt, rpx in routes_px:
            rp = ease_io((t - rt["t"]) / rt.get("dur", 1.8))
            if 0 < rp <= 1.0:
                n = max(2, int(round(rp * len(rpx))))
                sc_pts = to_scr(rpx[:n])
                ps = np.round(sc_pts).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [ps], False, (8, 12, 20), 9, cv2.LINE_AA)
                cv2.polylines(frame, [ps], False, (7, 193, 255), 4, cv2.LINE_AA)
                draw_vehicle_icon(frame, sc_pts[-1], sc_pts[-2], kind=rt["icon"])

        # Task 7: Neon hook ripple ring
        if 0.4 <= t <= 4.2:
            hx, hy = hook_xy[0] * zoom_eff + M[0, 2], hook_xy[1] * zoom_eff + M[1, 2]
            draw_neon_ripple(frame, (hx, hy), t)
        for beat in cues.get("beats", []):
            elapsed = t - beat["t"]
            if beat["kind"] != "hook" and 0.0 <= elapsed <= 0.9:
                bx, by = ll2px(beat["focus_ll"][0], beat["focus_ll"][1], z, tx0, ty0)
                draw_neon_ripple(
                    frame,
                    (bx * zoom_eff + M[0, 2], by * zoom_eff + M[1, 2]),
                    elapsed,
                    color=(7, 193, 255) if beat["kind"] in {"date", "stat"} else (94, 197, 34),
                )

        # --- SINGLE-PASS PIL UI OVERLAY ---
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        ui_boxes = []

        # Top hook/beat pill
        hook = next((beat for beat in cues.get("beats", []) if beat["kind"] == "hook"), None)
        ptxt = hook["title"] if hook else cues["hook_pill"]
        pt0 = hook["t"] if hook else 0.45
        for beat in cues.get("beats", []):
            if t >= beat["t"] and beat["kind"] != "hook":
                ptxt, pt0 = beat["title"], beat["t"]
        for ln in cues["lines"]:
            if t >= ln["t"] and ln.get("pill"):
                ptxt, pt0 = ln["pill"], ln["t"]
        if cues["cta"] and t >= cues["cta"]["t"]:
            ptxt, pt0 = cues["cta"].get("pill", "WOULD YOU CLAIM IT?"), cues["cta"]["t"]
        ps = overshoot((t - pt0) / 0.25)
        if ps > 0.05:
            bb = dr.textbbox((0, 0), ptxt, font=fonts["pill"])
            pw, ph = int((bb[2] - bb[0] + 52 * sc_ui) * ps), int((bb[3] - bb[1] + 24 * sc_ui) * ps)
            py = int(148 * sc_ui)
            box = (W // 2 - pw // 2, py - ph // 2, W // 2 + pw // 2, py + ph // 2)
            dr.rounded_rectangle(box, radius=ph // 2, fill=(12, 17, 28, 240), outline=(255, 193, 7, 255), width=max(2, int(4 * sc_ui)))
            if ps > 0.7:
                dr.text((W // 2, py), ptxt, font=fonts["pill"], fill=(255, 255, 255, 255), anchor="mm")
            ui_boxes.append(box)

        # Task 7: Year ticker (top right)
        for yr in cues["years"]:
            if t >= yr["t"]:
                active_year = yr["year"]
        if active_year:
            yb = draw_year_ticker(dr, W, int(238 * sc_ui), active_year, fonts["ticker"], sc_ui)
            ui_boxes.append(yb)

        # Task 7: Stat card (spring bounce, 1.8s duration)
        for st in cues["stats"]:
            if st["t"] <= t <= st["t"] + 1.8:
                sb = draw_stat_card(dr, (int(W * 0.26), int(330 * sc_ui)), st["value"], st.get("sub", ""),
                                    (t - st["t"]) / 0.45, fonts["stat"], fonts["label"], sc_ui)
                if sb:
                    ui_boxes.append(sb)

        # Task 7: Measuring line
        for ml in cues["measuring_lines"]:
            if ml["t"] <= t <= ml["t"] + 2.6:
                p0 = ll2px(ml["from"][0], ml["from"][1], z, tx0, ty0)
                p1 = ll2px(ml["to"][0], ml["to"][1], z, tx0, ty0)
                s0 = (p0[0] * zoom_eff + M[0, 2], p0[1] * zoom_eff + M[1, 2])
                s1 = (p1[0] * zoom_eff + M[0, 2], p1[1] * zoom_eff + M[1, 2])
                mb = draw_measuring_line(frame, dr, s0, s1, ml["label"], (t - ml["t"]) / 0.9, fonts["label"], sc_ui)
                if mb:
                    ui_boxes.append(mb)

        # Task 3: Country flag badge + typed name tag (clamped strictly above 74% height!)
        for c in cues["countries"]:
            if c.get("hide_at") and t >= c["hide_at"]:
                continue
            dt = t - (c["t"] + 0.45)
            if dt >= 0:
                meta["label_frames"][c["name"]] += 1
                ls = overshoot(dt / 0.25) * (1.0 + 0.03 * math.sin(dt * 8.0))
                asset = country_assets[c["iso_a3"]]
                lx_w, ly_w = ll2px(c["label_ll"][0], c["label_ll"][1], z, tx0, ty0)
                lx, ly = _clamp_box(lx_w * zoom_eff + M[0, 2], ly_w * zoom_eff + M[1, 2],
                                    int(90 * sc_ui), int(65 * sc_ui), W, cap_band_top, margin)
                bs = asset["bdg"].resize((max(1, int(asset["bdg"].width * ls * sc_ui)),
                                          max(1, int(asset["bdg"].height * ls * sc_ui))), Image.LANCZOS)
                ov.alpha_composite(bs, (lx - bs.width // 2, ly - bs.height // 2 - int(14 * sc_ui)))
                # Type-in name tag
                n_ch = max(1, int(round(len(c["name"]) * min(1.0, dt / 0.45))))
                dr.text((lx, ly + bs.height // 2 + int(10 * sc_ui)), c["name"][:n_ch].upper(),
                        font=fonts["label"], fill=(255, 255, 255, 255),
                        stroke_width=max(2, int(4 * sc_ui)), stroke_fill=(0, 0, 0, 255), anchor="mm")
                ui_boxes.append((lx - bs.width // 2, ly - bs.height // 2 - int(14 * sc_ui),
                                 lx + bs.width // 2, ly + bs.height // 2 + int(28 * sc_ui)))

        # Task 7: Zone typed tags (check/X) & crossed-out tile
        cta_t = cues["cta"]["t"] if cues["cta"] else dur + 1
        for zn, _, lxy in zones_px:
            if zn["t"] <= t < cta_t:
                meta["label_frames"][zn["label"]] += 1
                bx, by = _clamp_box(lxy[0] * zoom_eff + M[0, 2], lxy[1] * zoom_eff + M[1, 2] + zn.get("dy", 0) * sc_ui,
                                    int(215 * sc_ui), int(40 * sc_ui), W, cap_band_top, margin)
                if zn.get("crossed"):
                    zb = draw_crossed_tile(dr, (bx, by), zn["label"], (t - zn["t"]) / 0.3, fonts["label"], sc_ui)
                else:
                    zb = draw_typed_tag(dr, (bx, by), zn["label"], (t - zn["t"]) / 0.5, fonts["label"],
                                        ok=bool(zn.get("ok", True)), sc_ui=sc_ui)
                if zb:
                    ui_boxes.append(zb)

        # Task 7: Rubber stamp
        for st in cues["stamps"]:
            if st["t"] <= t < cta_t:
                sb = draw_stamp(ov, (W // 2, int(H * 0.44)), st["text"], t - st["t"], fonts["stamp"], sc_ui)
                if sb:
                    ui_boxes.append(sb)

        # Pulsing CTA buttons (strictly above caption band!)
        if cues["cta"] and t >= cues["cta"]["t"]:
            pul = 1.0 + 0.055 * math.sin((t - cues["cta"]["t"]) * 7.0)
            bw, bh = int(200 * pul * sc_ui), int(76 * pul * sc_ui)
            cy_btn = int(H * 0.67)  # safely above 74% ceiling
            for dx, lbl, bg in [(-220, cues["cta"].get("left", "YES"), (22, 163, 74, 245)),
                                (220, cues["cta"].get("right", "NO"), (220, 38, 38, 245))]:
                cx_btn = W // 2 + int(dx * sc_ui)
                box = (cx_btn - bw // 2, cy_btn - bh // 2, cx_btn + bw // 2, cy_btn + bh // 2)
                dr.rounded_rectangle(box, radius=bh // 2, fill=bg, outline=(255, 255, 255, 255), width=max(2, int(4 * sc_ui)))
                dr.text((cx_btn, cy_btn), lbl, font=fonts["cta"], fill=(255, 255, 255, 255), anchor="mm")
                ui_boxes.append(box)

        # Captions strictly inside 78-88% band (Task 6)
        cap_box = None
        for ch in chunks:
            if ch["s"] <= t <= ch["e"]:
                dr.text((W // 2, cap_y), ch["t"].upper(), font=fonts["cap"],
                        fill=(255, 255, 255, 255), stroke_width=max(3, int(7 * sc_ui)), stroke_fill=(0, 0, 0, 255), anchor="mm")
                cap_box = dr.textbbox((W // 2, cap_y), ch["t"].upper(), font=fonts["cap"], anchor="mm")
                break

        meta["text_boxes"].append({"t": round(t, 4), "cap": cap_box, "ui": ui_boxes})
        ov_arr = np.asarray(ov)
        _blend_band(frame, ov_arr, 0, int(H * 0.25))
        _blend_band(frame, ov_arr, int(H * 0.25), int(H * 0.90))
        ff.stdin.write(frame.tobytes())
        if (fi + 1) % max(1, FPS * 3) == 0 or fi + 1 == tot_f:
            print(f"  Frame {fi + 1}/{tot_f} ({(fi + 1) * 100 // tot_f}%)")

    ff.stdin.close()
    ff.wait()
    return out_mp4, meta
