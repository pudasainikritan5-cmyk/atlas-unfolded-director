import asyncio, os, subprocess, wave
import numpy as np
import edge_tts

SR = 44100
VOICE = "en-US-AndrewMultilingualNeural"

def _save_wav(path, arr):
    arr = np.clip(arr, -1.0, 1.0)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())

async def _tts_async(sentences, work_dir):
    wavs = []
    for i, item in enumerate(sentences):
        txt = item["text"] if isinstance(item, dict) else item[0]
        rate = item.get("rate", "+2%") if isinstance(item, dict) else (item[1] if len(item) > 1 else "+2%")
        pitch = item.get("pitch", "+0Hz") if isinstance(item, dict) else (item[2] if len(item) > 2 else "+0Hz")
        mp3 = os.path.join(work_dir, f"s_{i}.mp3")
        wav = os.path.join(work_dir, f"s_{i}.wav")
        await edge_tts.Communicate(txt, VOICE, rate=rate, pitch=pitch).save(mp3)
        subprocess.run([
            "ffmpeg", "-y", "-i", mp3, "-ar", str(SR), "-ac", "1",
            "-af", "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,"
                   "areverse,silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,areverse",
            wav
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        wavs.append(wav)
    concat_txt = os.path.join(work_dir, "concat.txt")
    with open(concat_txt, "w") as f:
        for w in wavs:
            f.write(f"file '{os.path.abspath(w)}'\n")
    out_wav = os.path.join(work_dir, "voice.wav")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", out_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_wav

def generate_voiceover(sentences, work_dir):
    try:
        asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            return ex.submit(lambda: asyncio.run(_tts_async(sentences, work_dir))).result()
    except RuntimeError:
        return asyncio.run(_tts_async(sentences, work_dir))

def build_sfx_pack(work_dir, duration):
    # Locked harmonic chime (M14: NEVER use white-noise pen hiss on borders!)
    tc = np.linspace(0, 0.42, int(SR * 0.42))
    _save_wav(os.path.join(work_dir, "sfx_chime.wav"),
              0.42 * (np.sin(2 * np.pi * 880 * tc) + 0.5 * np.sin(2 * np.pi * 1320 * tc)) * np.exp(-9 * tc))
    tp = np.linspace(0, 0.14, int(SR * 0.14))
    _save_wav(os.path.join(work_dir, "sfx_pop.wav"),
              0.48 * np.sin(2 * np.pi * (680 - 360 * tp / 0.14) * tp) * np.exp(-26 * tp))
    tw = np.linspace(0, 0.45, int(SR * 0.45))
    _save_wav(os.path.join(work_dir, "sfx_whoosh.wav"),
              0.30 * np.random.default_rng(7).standard_normal(len(tw)) * np.exp(-((tw - 0.18) / 0.12) ** 2))
    ta = np.linspace(0, 0.28, int(SR * 0.28))
    _save_wav(os.path.join(work_dir, "sfx_alert.wav"),
              0.34 * np.sin(2 * np.pi * 520 * ta) * np.exp(-9 * ta) * (np.sin(2 * np.pi * 18 * ta) > 0))
    tt = np.linspace(0, 0.08, int(SR * 0.08))
    _save_wav(os.path.join(work_dir, "sfx_tick.wav"),
              0.40 * np.sin(2 * np.pi * 1400 * tt) * np.exp(-40 * tt))
    tb = np.linspace(0, duration, int(SR * duration))
    _save_wav(os.path.join(work_dir, "bed.wav"),
              0.022 * (np.sin(2 * np.pi * 110 * tb) + 0.5 * np.sin(2 * np.pi * 165 * tb)
                       + 0.3 * np.sin(2 * np.pi * 220 * tb) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.22 * tb))))

def mix_master(voice_wav, sfx_events, duration, work_dir):
    build_sfx_pack(work_dir, duration)
    out_wav = os.path.join(work_dir, "final_audio.wav")
    inputs = ["-i", voice_wav, "-i", os.path.join(work_dir, "bed.wav")]
    fc = [f"[0:a]apad=whole_dur={duration:.3f}[v]", "[1:a]volume=0.8[b]"]
    lbls = ["[v]", "[b]"]
    for idx, (st, kind, vol) in enumerate(sfx_events, start=2):
        fn = os.path.join(work_dir, f"sfx_{kind}.wav")
        if os.path.exists(fn) and 0 <= st < duration:
            inputs += ["-i", fn]
            fc.append(f"[{idx}:a]volume={vol:.2f},adelay={int(st * 1000)}|{int(st * 1000)}[s{idx}]")
            lbls.append(f"[s{idx}]")
    fc.append(f"{''.join(lbls)}amix=inputs={len(lbls)}:duration=first:normalize=0,"
              f"loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
    subprocess.run(
        ["ffmpeg", "-y"] + inputs + ["-filter_complex", ";".join(fc), "-map", "[aout]", "-t", f"{duration:.3f}", out_wav],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    return out_wav
