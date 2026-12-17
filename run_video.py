import argparse, json, os, shutil, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON file containing map geometry and visual cue data")
    ap.add_argument("--script-file", help="UTF-8 narration text; replaces the sentences in --config")
    ap.add_argument("--voice", help="Edge TTS voice name (defaults to config voice or the built-in narrator)")
    ap.add_argument("--mode", choices=["preview", "draft", "test6s", "final"], default="draft")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/AtlasUnfolded_Videos")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    voice = args.voice or cfg.get("voice")
    if voice:
        os.environ["ATLAS_TTS_VOICE"] = voice

    from align import align_script_words, chunk_captions, voice_duration
    from audio import generate_voiceover, mix_master
    from director import build_cue_plan
    from geo import fetch_basemap, load_natural_earth, prepare_country_asset
    from qa_gates import run_qa_gates
    from regression import run_regression
    from render_cv import render_video

    if args.script_file:
        with open(args.script_file, "r", encoding="utf-8") as f:
            paragraphs = [line.strip() for line in f if line.strip()]
        if not paragraphs:
            ap.error("--script-file must contain at least one non-empty line")
        cfg["sentences"] = [{"text": line} for line in paragraphs]
    with open("glossary.json", "r", encoding="utf-8") as f:
        glossary = json.load(f)

    work = "/content/current_video"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    script_text = " ".join(s["text"] for s in cfg["sentences"])

    print("[1/5] Generating expressive voiceover...")
    voice_wav = generate_voiceover(cfg["sentences"], work)
    v_dur = voice_duration(voice_wav)
    dur = round(v_dur + 0.5, 2)

    print("[2/5] Forced-aligning exact SCRIPT words + atomic glossary tokens...")
    words = align_script_words(voice_wav, script_text, glossary, work)
    chunks = chunk_captions(words)

    print("[3/5] Loading cached satellite tiles, Natural Earth borders & cover/contain flags...")
    m = cfg["map"]
    base_bgr = fetch_basemap(m["z"], m["tx0"], m["tx1"], m["ty0"], m["ty1"])
    ne_json = load_natural_earth()
    c_assets, bboxes = {}, {}
    for c in cfg.get("countries", []):
        asset = prepare_country_asset(ne_json, base_bgr, c["iso_a3"], c["iso2"], m["z"], m["tx0"], m["ty0"])
        c_assets[c["iso_a3"]] = asset
        bboxes[c["iso_a3"]] = asset["bbox_ll"]

    cues = build_cue_plan(cfg, words, dur, country_bboxes=bboxes)
    with open(os.path.join(work, "cue_plan.json"), "w", encoding="utf-8") as f:
        json.dump(cues, f, indent=2)
    if args.mode == "preview":
        print("PREVIEW complete ->", os.path.join(work, "cue_plan.json"))
        return

    print("[4/5] Mixing layered SFX with sidechain voice ducking (-14 LUFS)...")
    final_wav = mix_master(voice_wav, cues["sfx"], dur, work)

    suffix = f"_{args.mode}" if args.mode != "final" else ""
    out_name = f"{cfg['id']}{suffix}.mp4"
    out_mp4 = os.path.join(work, out_name)
    print(f"[5/5] Rendering {out_name} (mode={args.mode})...")
    _, meta = render_video(cfg, cues, chunks, base_bgr, c_assets, final_wav, out_mp4, mode=args.mode)

    qa_ok, qa_res = run_qa_gates(out_mp4, meta, script_text.split(), glossary, chunks, c_assets, words)
    reg_ok = run_regression(out_mp4, qa_res)

    if not (qa_ok and reg_ok):
        print(f"\nBLOCKED: QA/Regression FAILED (mode={args.mode}). NOT copying to Drive as final.")
        sys.exit(1)

    if os.path.isdir(args.out_dir) or args.out_dir.startswith("/content/drive"):
        os.makedirs(args.out_dir, exist_ok=True)
        dst = os.path.join(args.out_dir, out_name)
        shutil.copy2(out_mp4, dst)
        print(f"ALL GATES PASSED ({args.mode.upper()}) & SAVED TO DRIVE: {dst}")

if __name__ == "__main__":
    main()
