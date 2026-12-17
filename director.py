import json, math, os, re

EFFECTS_LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "effects_log.json")

TRAVEL_VERBS = {
    "fly": "plane", "plane": "plane", "flight": "plane",
    "ship": "ship", "ships": "ship", "cargo": "ship", "sea": "ship", "coast": "ship",
    "train": "train", "rail": "train", "railway": "train",
}

def _find_word_time(words, keyword, fallback=0.0):
    kw = re.sub(r"[^a-z0-9]", "", keyword.lower())
    for w in words:
        if kw and kw in re.sub(r"[^a-z0-9]", "", w["w"].lower()):
            return max(0.0, round(w["s"] - 0.05, 3))
    return fallback

def fit_bbox_zoom(bbox_ll, z, tx0, ty0, frame_w=1080, fill_ratio=0.80):
    # Compute zoom fitting the country/zone bounding box to fill_ratio of frame width
    min_lo, min_la, max_lo, max_la = bbox_ll
    world_px = (2 ** z) * 256
    dx = max(4.0, (max_lo - min_lo) / 360.0 * world_px)
    return max(0.45, min(1.30, (frame_w * fill_ratio) / dx))

def generate_config_from_script(video_id, script_sentences, places):
    # Accepts ONLY script + list of places (Task 5)
    return {
        "id": video_id,
        "hook_pill": "WATCH THIS BORDER",
        "sentences": [{"text": s, "rate": "+3%" if i == 0 else "+1%", "pitch": "+1Hz" if i == 0 else "+0Hz"}
                      for i, s in enumerate(script_sentences)],
        "places": places,
        "countries": [p for p in places if p.get("iso_a3")],
        "lines": [],
        "zones": [p for p in places if p.get("kind") == "zone"],
        "routes": [],
        "cta": {"cue": "comment", "pill": "WOULD YOU CLAIM IT?", "left": "YES", "right": "NO"},
    }

def build_cue_plan(cfg, words, duration, country_bboxes=None):
    country_bboxes = country_bboxes or {}
    cues = {
        "duration": duration,
        "hook_pill": cfg.get("hook_pill", "NO-MAN'S LAND"),
        "countries": [],
        "lines": [],
        "zones": [],
        "routes": [],
        "stats": [],
        "years": [],
        "measuring_lines": cfg.get("measuring_lines", []),
        "stamps": cfg.get("stamps", []),
        "sfx": [(0.12, "whoosh", 0.30)],
        "cta": None,
        "camera_kf": [],
    }

    for c in cfg.get("countries", []):
        t0 = _find_word_time(words, c.get("cue", c["name"]), c.get("time", 4.0))
        cues["countries"].append({**c, "t": t0})
        cues["sfx"].append((t0, "chime", 0.28))
        cues["sfx"].append((round(t0 + 0.55, 3), "pop", 0.22))

    for ln in cfg.get("lines", []):
        t0 = _find_word_time(words, ln.get("cue", ""), ln.get("time", 10.0))
        cues["lines"].append({**ln, "t": t0, "approximate": bool(ln.get("approximate", True))})
        cues["sfx"].append((t0, "whoosh", 0.22))

    for z in cfg.get("zones", []):
        t0 = _find_word_time(words, z.get("cue", z["label"]), z.get("time", 14.0))
        cues["zones"].append({**z, "t": t0, "approximate": bool(z.get("approximate", True))})
        cues["sfx"].append((t0, "pop", 0.25))

    for st in cues["stamps"]:
        st["t"] = _find_word_time(words, st.get("cue", "refuse"), duration * 0.72)
        cues["sfx"].append((st["t"], "stamp", 0.32))

    for ml in cues["measuring_lines"]:
        ml["t"] = _find_word_time(words, ml.get("cue", "trapezoid"), 6.0)
        cues["sfx"].append((ml["t"], "tick", 0.22))

    # Auto-detect spoken numbers / years / percentages / dollar values (Task 7)
    seen = set()
    for w in words:
        clean = w["w"].strip(".,!?—")
        if re.fullmatch(r"(18|19|20)\d{2}", clean) and clean not in seen:
            seen.add(clean)
            t0 = max(0.0, round(w["s"] - 0.05, 3))
            cues["years"].append({"year": clean, "t": t0})
            cues["stats"].append({"value": clean, "sub": "YEAR DRAWN", "t": t0})
            cues["sfx"].append((t0, "tick", 0.22))
        elif re.search(r"(\$\d+|\d+%|\d+[xX]\b)", clean) and clean not in seen:
            seen.add(clean)
            t0 = max(0.0, round(w["s"] - 0.05, 3))
            cues["stats"].append({"value": clean, "sub": "KEY STAT", "t": t0})
            cues["sfx"].append((t0, "tick", 0.22))

    cta_cfg = cfg.get("cta")
    if cta_cfg:
        t_cta = _find_word_time(words, cta_cfg.get("cue", "planted"), max(0.0, duration - 4.5))
        cues["cta"] = {**cta_cfg, "t": t_cta}
        cues["sfx"].append((t_cta, "pop", 0.26))

    # Auto-camera from REAL geometry bounding boxes (Task 5, no hand-written keyframes required!)
    m = cfg["map"]
    hook_ll = m["hook_ll"]
    if cfg.get("camera_kf"):
        cues["camera_kf"] = cfg["camera_kf"]
    else:
        kfs = [[0.0, hook_ll[0], hook_ll[1], 0.52], [3.6, hook_ll[0], hook_ll[1], 0.72]]
        for c in sorted(cues["countries"], key=lambda x: x["t"]):
            bb = country_bboxes.get(c["iso_a3"])
            if bb:
                clon, clat = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                zm = fit_bbox_zoom(bb, m["z"], m["tx0"], m["ty0"], 1080, 0.80)
            else:
                clon, clat, zm = c["label_ll"][0], c["label_ll"][1], 0.82
            kfs.append([round(c["t"] + 0.4, 2), clon, clat, zm])
        kfs.append([round(duration, 2), hook_ll[0], hook_ll[1], 1.18])
        # Guarantee strictly increasing timestamps & gentle drift
        clean_kfs = []
        for kf in sorted(kfs, key=lambda x: x[0]):
            if not clean_kfs or kf[0] > clean_kfs[-1][0] + 0.2:
                clean_kfs.append(kf)
        cues["camera_kf"] = clean_kfs

    # Add whoosh SFX ONLY on camera moves (>15% zoom delta)
    for i in range(1, len(cues["camera_kf"])):
        if abs(cues["camera_kf"][i][3] - cues["camera_kf"][i - 1][3]) >= 0.15:
            cues["sfx"].append((max(0.0, round(cues["camera_kf"][i - 1][0], 3)), "whoosh", 0.20))

    cues["sfx"] = sorted(cues["sfx"], key=lambda x: x[0])

    # Log used effects to effects_log.json (Task 2)
    try:
        log = []
        if os.path.exists(EFFECTS_LOG_PATH):
            with open(EFFECTS_LOG_PATH, "r", encoding="utf-8") as f:
                log = json.load(f)
        log.append({
            "video_id": cfg.get("id", "unknown"),
            "effects": {
                "countries": len(cues["countries"]),
                "lines": len(cues["lines"]),
                "zones": len(cues["zones"]),
                "stats": len(cues["stats"]),
                "years": len(cues["years"]),
                "measuring_lines": len(cues["measuring_lines"]),
                "stamps": len(cues["stamps"]),
                "cta": bool(cues["cta"]),
            }
        })
        with open(EFFECTS_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(log[-50:], f, indent=2)
    except Exception:
        pass

    return cues
