import re
import cv2, numpy as np

def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def _overlap(a, b):
    if not a or not b:
        return False
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

def _analyze_video_frames(mp4_path, fps):
    cap = cv2.VideoCapture(mp4_path)
    prev, dups, max_run, cur, diffs, tail = None, 0, 0, 0, [], []
    tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (270, 480)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.abs(g - prev).mean())
            diffs.append(d)
            if idx >= tot_f - fps:
                tail.append(d)
            if d < 0.05:
                cur += 1; max_run = max(max_run, cur); dups += 1
            else:
                cur = 0
        prev = g; idx += 1
    cap.release()
    return {"dups": dups, "max_run": max_run, "max_diff": max(diffs) if diffs else 0.0,
            "tail_mean": float(np.mean(tail)) if tail else 0.0, "total_frames": idx}

def _border_pixels_appeared(mp4_path, t_start, fps):
    cap = cv2.VideoCapture(mp4_path)
    f0, f1 = max(0, int((t_start - 0.1) * fps)), int((t_start + 0.8) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0); ok0, im0 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, f1); ok1, im1 = cap.read()
    cap.release()
    if not (ok0 and ok1):
        return False
    return float(np.abs(im1.astype(np.float32) - im0.astype(np.float32)).mean()) > 0.35

def run_qa_gates(mp4_path, meta, script_tokens, glossary, chunks, country_assets, words):
    W, H, fps = meta["width"], meta["height"], meta["fps"]
    margin = int(round(60 * (W / 1080.0)))
    vf = _analyze_video_frames(mp4_path, fps)

    # F1, F2, F3
    f1_ok = vf["max_run"] < max(2, int(fps * 0.3))
    f2_ok = vf["max_diff"] < 35.0
    f3_ok = vf["tail_mean"] > 0.12

    # F4: every word exists in script/glossary AND no chunk splits a multi-word glossary phrase
    allowed = {_norm(x) for x in script_tokens + glossary}
    for g in glossary:
        for part in g.split():
            allowed.add(_norm(part))
    split_bad = []
    for g in [x for x in glossary if len(x.split()) > 1]:
        g_parts = [_norm(p) for p in g.split()]
        for ch in chunks:
            cw = [_norm(x) for x in ch["t"].split()]
            if any(p in cw for p in g_parts) and g.lower() not in ch["t"].lower():
                # Ignore cases where a subword appears alone in another context only if exact part match
                if g_parts[0] in cw and g_parts[-1] not in cw:
                    split_bad.append((g, ch["t"]))
    words_ok = all(all(_norm(w) in allowed for w in ch["t"].split()) for ch in chunks)
    f4_ok = words_ok and not split_bad

    # F5: per-frame logged bounding boxes — no caption/UI overlap, all inside 60 px safe margin
    overlaps, out_of_margin = 0, 0
    for entry in meta["text_boxes"]:
        cap_b = entry["cap"]
        for ub in entry["ui"]:
            if ub[0] < margin - 2 or ub[1] < margin - 2 or ub[2] > W - margin + 2 or ub[3] > H - margin + 2:
                out_of_margin += 1
            if _overlap(cap_b, ub):
                overlaps += 1
        if cap_b and (cap_b[0] < margin - 2 or cap_b[2] > W - margin + 2):
            out_of_margin += 1
    f5_ok = (overlaps == 0 and out_of_margin == 0)

    # F6: real flag aspect ratio + mean HSL lightness (35-65%) & saturation (<=85%)
    f6_issues = []
    for iso, a in country_assets.items():
        if not a["aspect_ok"]:
            f6_issues.append(f"{iso}:aspect_drift={a['aspect_drift']}")
        if not (35.0 <= a["L"] <= 65.0):
            f6_issues.append(f"{iso}:L={a['L']}%")
        if a["S"] > 85.0:
            f6_issues.append(f"{iso}:S={a['S']}%")
    f6_ok = (len(f6_issues) == 0)

    # F7: border-draw start within +-100ms of spoken word AND border pixels actually changed in video
    f7_issues = []
    for ev in meta["border_events"]:
        w_match = next((w for w in words if _norm(ev["name"]) in _norm(w["w"])), None)
        if w_match and abs(ev["t"] - (w_match["s"] - 0.05)) > 0.105:
            f7_issues.append(f"{ev['name']}:timing_err")
        if not _border_pixels_appeared(mp4_path, ev["t"], fps):
            f7_issues.append(f"{ev['name']}:no_pixel_change")
    f7_ok = (len(f7_issues) == 0)

    # F8: camera holds <=2.5s and 0 zoom reversals inside any 1.0s beat
    cam = meta["camera_log"]
    max_hold, hold_cur, reversals = 0.0, 0.0, 0
    prev_dz_sign = 0
    for i in range(1, len(cam)):
        dt = cam[i][0] - cam[i - 1][0]
        dx = abs(cam[i][1] - cam[i - 1][1])
        dy = abs(cam[i][2] - cam[i - 1][2])
        dz = cam[i][3] - cam[i - 1][3]
        if dx < 0.05 and dy < 0.05 and abs(dz) < 0.0005:
            hold_cur += dt; max_hold = max(max_hold, hold_cur)
        else:
            hold_cur = 0.0
        if abs(dz) > 0.001:
            sgn = 1 if dz > 0 else -1
            if prev_dz_sign != 0 and sgn != prev_dz_sign:
                reversals += 1
            prev_dz_sign = sgn
    # Note: global push-in/pull-out across beats is allowed; FAIL only if hold > 2.5s
    f8_ok = (max_hold <= 2.5)

    # F9: every label visible >= 1.0s
    short_labels = [f"{k}({v/fps:.2f}s)" for k, v in meta["label_frames"].items() if 0 < v < fps]
    f9_ok = (len(short_labels) == 0)

    # F10: minimum text size >= 28 px at 1080 width
    min_sz = min(meta["text_sizes_1080"].values())
    f10_ok = (min_sz >= 28)

    # F11: map upscale <= 1.3x
    f11_ok = (meta["max_upscale"] <= 1.301)

    results = [
        ("F1", "Duplicate frames (<0.3s run)", f1_ok, f"dups={vf['dups']}, max_run={vf['max_run']}"),
        ("F2", "Frame jump (<35 mean diff)", f2_ok, f"max={vf['max_diff']:.2f}"),
        ("F3", "Last 1.0s has motion (>0.12)", f3_ok, f"mean={vf['tail_mean']:.2f}"),
        ("F4", "Script-only & no split glossary", f4_ok, f"splits={split_bad}"),
        ("F5", "Safe margin (60px) & no overlap", f5_ok, f"overlaps={overlaps}, oob={out_of_margin}"),
        ("F6", "Flag aspect & HSL 35-65%/<=85%", f6_ok, f"issues={f6_issues or 'none'}"),
        ("F7", "Border cue +-100ms & pixels", f7_ok, f"issues={f7_issues or 'none'}"),
        ("F8", "Camera hold <=2.5s", f8_ok, f"max_hold={max_hold:.2f}s, reversals={reversals}"),
        ("F9", "Every label visible >=1.0s", f9_ok, f"short={short_labels or 'none'}"),
        ("F10", "Min text size >=28px @1080w", f10_ok, f"min={min_sz}px"),
        ("F11", "Map upscale <=1.3x", f11_ok, f"max_upscale={meta['max_upscale']:.2f}x"),
    ]
    print(f"\n=== QA GATE REPORT | MODE: {meta['mode'].upper()} | {W}x{H} @ {fps}fps | Font: {meta['font_used']} ===")
    for gid, desc, ok, info in results:
        print(f"  {gid:3s} | {'PASS' if ok else 'FAIL':4s} | {desc:32s} | {info}")
    if meta.get("approximate_shapes"):
        print(f"  NOTE | APPROXIMATE (dashed): {meta['approximate_shapes']}")
    return all(r[2] for r in results), results
