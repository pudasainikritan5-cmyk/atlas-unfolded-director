import re

TRAVEL_VERBS = {
    "fly": "plane", "plane": "plane", "flight": "plane", "air": "plane",
    "ship": "ship", "ships": "ship", "cargo": "ship", "sea": "ship", "port": "ship", "strait": "ship",
    "train": "train", "rail": "train", "railway": "train",
}

def _find_word_time(words, keyword, fallback=0.0):
    kw = re.sub(r"[^a-z0-9]", "", keyword.lower())
    for w in words:
        if kw and kw in re.sub(r"[^a-z0-9]", "", w["w"].lower()):
            return max(0.0, round(w["s"] - 0.05, 3))
    return fallback

def build_cue_plan(cfg, words, duration):
    # Automatically detects script cues (numbers, years, travel verbs, countries, CTAs)
    # inspired by Route Logic, GeoGlobeTales, Map Unboxed, 60SecondClub, and GEOFAX.
    cues = {
        "duration": duration,
        "hook_pill": cfg.get("hook_pill", "WATCH THIS BORDER"),
        "countries": [],
        "lines": [],
        "zones": [],
        "routes": [],
        "stats": [],
        "sfx": [(0.10, "whoosh", 0.24), (0.75, "alert", 0.22)],
        "cta": None,
        "camera_kf": cfg.get("camera_kf", []),
    }

    # 1. Country border draws (A1: spoken word start -50ms, M14: harmonic chime)
    for c in cfg.get("countries", []):
        t0 = _find_word_time(words, c.get("cue", c["name"]), c.get("time", 4.0))
        cues["countries"].append({**c, "t": t0})
        cues["sfx"].append((t0, "chime", 0.26))
        cues["sfx"].append((round(t0 + 0.55, 3), "pop", 0.20))

    # 2. Historical / divider lines (e.g. 1899 straight line, 1902 jagged line, DMZ, Iron Curtain)
    for ln in cfg.get("lines", []):
        t0 = _find_word_time(words, ln.get("cue", ""), ln.get("time", 10.0))
        cues["lines"].append({**ln, "t": t0})
        cues["sfx"].append((t0, "whoosh" if ln.get("style") == "straight" else "alert", 0.22))

    # 3. Highlighted disputed / special zones
    for z in cfg.get("zones", []):
        t0 = _find_word_time(words, z.get("cue", z["label"]), z.get("time", 14.0))
        cues["zones"].append({**z, "t": t0})
        cues["sfx"].append((t0, "pop", 0.25))

    # 4. Auto-detected or configured travel/trade routes with rotating vehicle icon
    for r in cfg.get("routes", []):
        t0 = _find_word_time(words, r.get("cue", ""), r.get("time", 6.0))
        icon = r.get("icon")
        if not icon:
            for w in words:
                k = re.sub(r"[^a-z]", "", w["w"].lower())
                if k in TRAVEL_VERBS:
                    icon = TRAVEL_VERBS[k]; break
        cues["routes"].append({**r, "icon": icon or "ship", "t": t0})
        cues["sfx"].append((t0, "whoosh", 0.22))

    # 5. Auto-detect spoken numbers / years / percentages / dollar stats for spring-bounce cards
    seen_stats = set()
    for w in words:
        if re.search(r"(\$\d+|\d+%|\b(18|19|20)\d{2}\b|\b\d+[xX]\b)", w["w"]):
            key = w["w"].strip(".,!?")
            if key not in seen_stats:
                seen_stats.add(key)
                cues["stats"].append({"text": key, "t": max(0.0, round(w["s"] - 0.05, 3))})
                cues["sfx"].append((max(0.0, round(w["s"] - 0.05, 3)), "tick", 0.22))

    # 6. Ending CTA auto-detection
    cta_cfg = cfg.get("cta")
    if cta_cfg:
        t_cta = _find_word_time(words, cta_cfg.get("cue", "claim"), max(0.0, duration - 4.5))
        cues["cta"] = {**cta_cfg, "t": t_cta}
        cues["sfx"].append((t_cta, "pop", 0.25))

    # Fallback camera path if not explicitly specified (wide opening -> mid -> close -> gentle drift)
    if not cues["camera_kf"]:
        b = cfg["map"]["center"]
        cues["camera_kf"] = [
            [0.0, b[0], b[1], 0.55],
            [round(duration * 0.22, 2), b[0], b[1], 1.15],
            [round(duration * 0.55, 2), b[0], b[1], 0.85],
            [round(duration * 0.85, 2), b[0], b[1], 1.55],
            [duration, b[0], b[1], 1.48],
        ]
    cues["sfx"] = sorted(cues["sfx"], key=lambda x: x[0])
    return cues
