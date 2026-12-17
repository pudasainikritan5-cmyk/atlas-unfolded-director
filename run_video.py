import argparse, json, os, shutil
from engine.align import align_script_words, chunk_captions, voice_duration
from engine.audio import generate_voiceover, mix_master
from engine.director import build_cue_plan
from engine.geo import fetch_basemap, load_natural_earth, prepare_country_asset
from engine.qa_gates import run_qa_gates
from engine.render_cv import render_video

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["preview", "draft", "test6s", "final"], default="draft")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/AtlasUnfolded_Videos")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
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

    print("[2/5] Forced-aligning exact SCRIPT words (D1-D3)...")
    words = align_script_words(voice_wav, script_text, work)
    chunks = chunk_captions(words)
    cues = build_cue_plan(cfg, words, dur)

    cue_path = os.path.join(work, "cue_plan.json")
    with open(cue_path, "w", encoding="utf-8") as f:
        json.dump(cues, f, indent=2)
    print(f"Auto-Director saved storyboard -> {cue_path}")
    print(f"  Countries: {[c['name']+'@'+str(c['t'])+'s' for c in cues['countries']]}")
    print(f"  Lines:     {len(cues['lines'])} | Zones: {len(cues['zones'])} | Routes: {len(cues['routes'])} | Stats: {len(cues['stats'])}")
    if args.mode == "preview":
        print("PREVIEW ONLY complete. Inspect cue_plan.json above before running draft/final.")
        return

    print("[3/5] Mixing harmonic chime SFX & -14 LUFS master...")
    final_wav = mix_master(voice_wav, cues["sfx"], dur, work)

    print("[4/5] Loading cached satellite tiles, Natural Earth borders & cover-fit flags...")
    m = cfg["map"]
    base_bgr = fetch_basemap(m["z"], m["tx0"], m["tx1"], m["ty0"], m["ty1"])
    ne_json = load_natural_earth()
    c_assets = {}
    for c in cues["countries"]:
        c_assets[c["iso_a3"]] = prepare_country_asset(ne_json, base_bgr, c["iso_a3"], c["iso2"], m["z"], m["tx0"], m["ty0"])

    suffix = f"_{args.mode}" if args.mode != "final" else ""
    out_name = f"{cfg['id']}{suffix}.mp4"
    out_mp4 = os.path.join(work, out_name)
    print(f"[5/5] Rendering {out_name} (mode={args.mode})...")
    _, fps = render_video(cfg, cues, chunks, base_bgr, c_assets, final_wav, out_mp4, mode=args.mode)
    ok = run_qa_gates(out_mp4, fps, script_text.split(), glossary, chunks, c_assets, cues)
    if os.path.isdir(args.out_dir) or args.out_dir.startswith("/content/drive"):
        os.makedirs(args.out_dir, exist_ok=True)
        dst = os.path.join(args.out_dir, out_name)
        shutil.copy2(out_mp4, dst)
        print(f"DONE ({'ALL PASS' if ok else 'CHECK FAILURES'}) & SAVED TO DRIVE: {dst}")
    else:
        print(f"DONE ({'ALL PASS' if ok else 'CHECK FAILURES'}): {out_mp4}")

if __name__ == "__main__":
    main()
