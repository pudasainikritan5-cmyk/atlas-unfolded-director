import json, math, os, re

EFFECTS_LOG_PATH = os.path.join(os.path.dirname(__file__), "effects_log.json")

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

def _sentence_start_times(sentences, words, duration):
    aligned = []
    for word in words:
        parts = re.findall(r"[a-z0-9]+", word["w"].lower())
        aligned.extend((part, word["s"]) for part in parts)

    starts = []
    cursor = 0
    for index, sentence in enumerate(sentences):
        text = sentence["text"] if isinstance(sentence, dict) else sentence
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        match_at = None
        if tokens:
            for pos in range(cursor, len(aligned) - len(tokens) + 1):
                if [item[0] for item in aligned[pos:pos + len(tokens)]] == tokens:
                    match_at = pos
                    break
        if match_at is not None:
            starts.append(aligned[match_at][1])
            cursor = match_at + len(tokens)
        else:
            starts.append(duration * index / max(1, len(sentences)))
    return starts

def _short_hook(text, max_chars=28):
    phrase = re.split(r"[.!?;:—]", text, maxsplit=1)[0].strip()
    if len(phrase) <= max_chars:
        return phrase.upper()
    shortened = phrase[:max_chars - 1].rsplit(" ", 1)[0].strip()
    return f"{shortened}…".upper()

def _detect_story_beats(sentences, words, duration):
    starts = _sentence_start_times(sentences, words, duration)
    beats = []
    patterns = (
        ("question", re.compile(r"\?|\bwould you\b|\bwhat if\b|\bwhich would\b", re.I), "YOUR TURN"),
        ("contrast", re.compile(r"\bbut\b|\bhowever\b|\byet\b|\bexcept\b|\bunlike\b", re.I), "THE TWIST"),
        ("reveal", re.compile(r"\bmeet\b|\bturns out\b|\bthe truth\b|\bhere'?s\b|\bin fact\b", re.I), "THE REVEAL"),
        ("stakes", re.compile(r"\bmeans\b|\bcauses?\b|\bforces?\b|\bso\b|\btherefore\b|\bwithout\b", re.I), "WHY IT MATTERS"),
        ("journey", re.compile(r"\btravel\b|\broute\b|\bfrom\b.+\bto\b|\bcross(?:es|ed)?\b", re.I), "THE JOURNEY"),
        ("list", re.compile(r"\bfirst\b|\bsecond\b|\bthird\b|\bfinally\b|\bone of\b|\b\d+ (?:ways|reasons|regions)\b", re.I), "THE BREAKDOWN"),
    )
    for index, sentence in enumerate(sentences):
        text = sentence["text"] if isinstance(sentence, dict) else sentence
        if index == 0:
            kind, title = "hook", _short_hook(text)
        else:
            year = re.search(r"\b(?:18|19|20)\d{2}\b", text)
            stat = _spoken_stat(text)
            if year:
                kind, title = "date", f"{year.group(0)} • THE TURNING POINT"
            elif stat:
                kind, title = "stat", "THE SCALE"
            else:
                found = next(((name, label) for name, pattern, label in patterns if pattern.search(text)), None)
                if not found:
                    continue
                kind, title = found
        beats.append({"kind": kind, "title": title.upper(), "t": round(starts[index], 3), "text": text})

    # Keep automatic emphasis legible instead of stacking several cards at once.
    filtered = []
    for beat in beats:
        if filtered and beat["t"] - filtered[-1]["t"] < 1.2 and beat["kind"] not in {"date", "stat", "question"}:
            continue
        filtered.append(beat)
    return filtered

def _sentence_focus(text, cfg, fallback):
    words = re.findall(r"[a-z0-9]+", text.lower())
    candidates = []
    for group in ("countries", "zones", "places"):
        for item in cfg.get(group, []):
            point = item.get("label_ll") or item.get("center_ll") or item.get("coordinates")
            if not point or len(point) < 2:
                continue
            for name in (item.get("name"), item.get("label"), item.get("cue")):
                if name:
                    name_words = re.findall(r"[a-z0-9]+", name.lower())
                    candidates.append((len(name_words), name_words, point))
    for _, name_words, point in sorted(candidates, reverse=True):
        size = len(name_words)
        if any(words[index:index + size] == name_words for index in range(len(words) - size + 1)):
            return [point[0], point[1]]
    return [fallback[0], fallback[1]]

def _spoken_stat(text):
    number = r"(?:\d[\d,.]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
    pattern = re.compile(
        rf"\b(?P<number>{number})(?:\s+(?P<scale>hundred|thousand|million|billion))?"
        r"(?:\s+(?P<unit>people|countries|regions|states|miles|kilometers|kilometres|percent|years))?\b",
        re.I,
    )
    scales = {"hundred": "H", "thousand": "K", "million": "M", "billion": "B"}
    words = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
        "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
        "eighteen": "18", "nineteen": "19", "twenty": "20",
    }
    for match in pattern.finditer(text):
        raw_number = match.group("number")
        scale = match.group("scale")
        unit = match.group("unit")
        if not (scale or unit or "%" in text or "$" in text):
            continue
        if re.fullmatch(r"(?:18|19|20)\d{2}", raw_number):
            continue
        value = words.get(raw_number.lower(), raw_number.replace(",", ""))
        if scale:
            value += scales[scale.lower()]
        elif unit == "percent" or (match.end() < len(text) and text[match.end():].lstrip().startswith("%")):
            value += "%"
        sub = unit.upper() if unit and unit.lower() != "percent" else "KEY STAT"
        return value, sub
    return None

def _sample_camera_path(keyframes, duration, max_gap=0.5):
    if len(keyframes) < 2:
        return keyframes

    sampled = [keyframes[0]]
    for left, right in zip(keyframes, keyframes[1:]):
        gap = right[0] - left[0]
        steps = max(1, math.ceil(gap / max_gap))
        for step in range(1, steps):
            u = step / steps
            t = left[0] + gap * u
            # Keep gentle reframing active through narration stretches without new landmarks.
            phase = 2.0 * math.pi * t / 4.2
            drift = math.sin(phase)
            zoom_pulse = 0.035 * math.sin(2.0 * math.pi * t / 3.6)
            sampled.append([
                round(t, 3),
                left[1] + (right[1] - left[1]) * u + 0.55 * drift,
                left[2] + (right[2] - left[2]) * u + 0.20 * (math.cos(phase) - 1.0),
                left[3] + (right[3] - left[3]) * u + zoom_pulse,
            ])
        sampled.append(right)
    return sampled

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
        "beats": _detect_story_beats(cfg.get("sentences", []), words, duration),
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

    hook_ll = cfg["map"]["hook_ll"]
    for beat in cues["beats"]:
        beat["focus_ll"] = _sentence_focus(beat["text"], cfg, hook_ll)
        if beat["kind"] == "stat":
            stat = _spoken_stat(beat["text"])
            if stat:
                cues["stats"].append({"value": stat[0], "sub": stat[1], "t": beat["t"]})
        if beat["kind"] in {"hook", "journey"}:
            cues["sfx"].append((beat["t"], "whoosh", 0.20))
        elif beat["kind"] in {"date", "stat"}:
            cues["sfx"].append((beat["t"], "tick", 0.20))
        else:
            cues["sfx"].append((beat["t"], "pop", 0.22))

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
        elif re.search(r"(\$\d+|\d+%|\b\d+[xX]\b)", clean) and clean not in seen:
            seen.add(clean)
            t0 = max(0.0, round(w["s"] - 0.05, 3))
            if not any(abs(stat["t"] - t0) < 1.5 for stat in cues["stats"]):
                cues["stats"].append({"value": clean, "sub": "KEY STAT", "t": t0})
                cues["sfx"].append((t0, "tick", 0.22))

    cta_cfg = cfg.get("cta")
    if cta_cfg:
        t_cta = _find_word_time(words, cta_cfg.get("cue", "planted"), max(0.0, duration - 4.5))
        cues["cta"] = {**cta_cfg, "t": t_cta}
        cues["sfx"].append((t_cta, "pop", 0.26))
    else:
        questions = [beat for beat in cues["beats"] if beat["kind"] == "question"]
        if questions and questions[-1]["t"] >= duration * 0.65:
            question = questions[-1]
            cues["cta"] = {
                "t": question["t"],
                "pill": "WHAT DO YOU THINK?",
                "left": "COMMENT",
                "right": "BELOW",
                "auto": True,
            }
            cues["sfx"].append((question["t"], "pop", 0.26))

    # Auto-camera from REAL geometry bounding boxes (Task 5, no hand-written keyframes required!)
    m = cfg["map"]
    if cfg.get("camera_kf"):
        cues["camera_kf"] = cfg["camera_kf"]
        cues["camera_linear"] = False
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
        for beat in cues["beats"]:
            if beat["kind"] == "hook":
                continue
            clon, clat = beat["focus_ll"]
            zoom = {"question": 0.72, "contrast": 0.82, "journey": 0.90}.get(beat["kind"], 0.98)
            kfs.append([round(min(duration, beat["t"] + 0.35), 2), clon, clat, zoom])
        kfs.append([round(duration, 2), hook_ll[0], hook_ll[1], 1.18])
        # Guarantee strictly increasing timestamps & gentle drift
        clean_kfs = []
        for kf in sorted(kfs, key=lambda x: x[0]):
            if not clean_kfs or kf[0] > clean_kfs[-1][0] + 0.2:
                clean_kfs.append(kf)
        cues["camera_kf"] = _sample_camera_path(clean_kfs, duration)
        cues["camera_linear"] = True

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
