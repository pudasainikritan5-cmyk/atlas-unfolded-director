import json, os

REG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "mistakes_registry.json")

def run_regression(video_path, qa_results):
    with open(REG_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)
    print(f"\nLoaded {len(registry)} registered mistakes")
    by_id = {gid: (ok, info) for gid, _, ok, info in qa_results}
    map_check = {
        "check_camera_motion": "F8",
        "check_subpixel_transforms": "F1",
        "check_caption_words_script_only": "F4",
        "check_glossary_integrity": "F4",
        "check_real_geometry": "F7",
        "check_flag_aspect_and_color": "F6",
        "check_border_draw_event": "F7",
        "check_post_reveal_tint": "F6",
        "check_frame_jumps": "F2",
        "check_tail_motion": "F3",
        "check_min_text_size": "F10",
        "check_label_safe_area": "F5",
        "check_map_upscale": "F11",
        "check_label_duration": "F9",
    }
    all_ok = True
    print("=== MISTAKE REGRESSION TABLE ===")
    for m in registry:
        gid = map_check.get(m["check"], "F1")
        ok, info = by_id.get(gid, (False, "missing gate"))
        if not ok:
            all_ok = False
        print(f"  {m['id']} | {'PASS' if ok else 'FAIL':4s} | {m['check']:32s} | {m['description']}")
    return all_ok
