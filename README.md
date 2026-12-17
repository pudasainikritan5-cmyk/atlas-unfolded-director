# Atlas Unfolded — script-led geography Shorts

Render vertical geography videos from a narration script and a matching JSON map/visual template. The director aligns narration to speech, detects hooks, contrasts, reveals, dates, scale facts, journeys, lists, and audience questions, then schedules map focus, animated emphasis, and sound effects. Map boundaries, locations, and other topic-specific geometry still come from the template; automatic beat detection does not invent or fact-check geography.

## Google Colab

Open `AtlasUnfolded.ipynb` in Colab and run its two cells. The first clones the repository, mounts Drive, and installs the runtime dependencies. The second accepts a UTF-8 `.txt` narration file and, for a new subject, its matching JSON map/visual config. If you upload only a script, the notebook uses the Bir Tawil demo config; do not use that output for a different topic. To run it manually:

```bash
python run_video.py --config /content/topic.json --script-file /content/script.txt --mode draft
```

Run a fast storyboard-only pass with `--mode preview`, then render a draft with `--mode draft`. Use `--mode final` only after reviewing the draft; it renders at `1080×1920 @ 60 fps` and takes longer. Outputs go to `/content/drive/MyDrive/AtlasUnfolded_Videos/` when Drive is mounted. Use `--out-dir /content/videos` to save elsewhere.

For a new topic, copy `bir_tawil.json` and update its map bounds, coordinates, countries, border/zone shapes, and cue words. The script file replaces narration only; it does not automatically discover accurate map geometry, create historical illustrations, or verify facts. Once the config is right, script timing, story-beat overlays, map focus moves to configured places, numeric/date cards, question CTA, captions, and synced sound cues are automatic.

## What the reference videos share

The four supplied examples are vertical 720×1280, 30 fps videos around 67–98 seconds long. Their common visual rhythm is map-first context, frequent regional reframes and colored-area reveals, clear place labels, short white outlined captions near the bottom, then timely dates/statistics/icons and a visual recap. The Florida example also uses custom historical character cutaways; those are authored assets, not something a script parser can safely invent. The engine now automates the repeatable map, emphasis, timing, and CTA patterns, but is not a frame-for-frame clone. Reference narration is a single, clear voice; the files' loudness averages roughly -16 to -17 dBFS, but that does not identify a voice model. Choose another available Edge TTS voice with `--voice VOICE_NAME` or the config's `voice` field; list choices with `python -m edge_tts --list-voices`.

## Setup and constraints

`bash setup_colab.sh` installs Python dependencies and FFmpeg. Rendering uses free/open map and boundary data sources, but downloading those sources requires internet access. The default Edge TTS voice also uses an online service; it has no API credits configured here, but this project cannot promise that any external service is unlimited, always available, or free forever. Final render speed depends on script length and the free Colab runtime.

Run the local beat-detection tests with:

```bash
python -m unittest
```
