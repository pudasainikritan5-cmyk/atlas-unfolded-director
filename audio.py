import asyncio, os, subprocess, wave, requests
import numpy as np

SR = 44100
VOICE = os.environ.get("ATLAS_TTS_VOICE", "en-US-AndrewMultilingualNeural")
SFX_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "sfx")

def _save_wav(path, arr):
    arr = np.clip(arr, -1.0, 1.0)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())

def _bandpass_noise(n, f_lo, f_hi, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(np.float32)
    return np.fft.irfft(spec * mask, n=n)

def ensure_sfx_pack(work_dir):
    # Check cached CC0 SFX in assets/sfx/ first; otherwise synthesize rich layered foley (zero pure sine beeps!)
    os.makedirs(SFX_DIR, exist_ok=True)
    paths = {}
    def get_or_build(kind, builder):
        cached = os.path.join(SFX_DIR, f"sfx_{kind}.wav")
        if os.path.exists(cached) and os.path.getsize(cached) > 2000:
            paths[kind] = cached
            return
        dst = os.path.join(work_dir, f"sfx_{kind}.wav")
        arr = builder()
        arr = arr / max(1e-6, np.max(np.abs(arr))) * 0.85
        _save_wav(dst, arr)
        paths[kind] = dst

    # Layered warm harmonic shimmer (border draw)
    def chime():
        t = np.linspace(0, 0.55, int(SR * 0.55))
        body = (0.55 * np.sin(2*np.pi*523.25*t) + 0.30 * np.sin(2*np.pi*783.99*t)
                + 0.22 * np.sin(2*np.pi*1046.5*t) + 0.12 * np.sin(2*np.pi*1567.98*t))
        air = 0.08 * _bandpass_noise(len(t), 2200, 6500, 11) * np.exp(-12 * t)
        env = (1 - np.exp(-90 * t)) * np.exp(-7.5 * t)
        return body * env + air

    # Crisp wooden/bubble transient pop (badges, tags)
    def pop():
        t = np.linspace(0, 0.14, int(SR * 0.14))
        sweep = np.sin(2*np.pi * (420 * np.exp(-18 * t) + 180) * t) * np.exp(-28 * t)
        click = 0.35 * _bandpass_noise(len(t), 1200, 4800, 3) * np.exp(-120 * t)
        return sweep + click

    # Airy filtered camera whoosh (ONLY on camera moves)
    def whoosh():
        t = np.linspace(0, 0.50, int(SR * 0.50))
        env = np.exp(-((t - 0.22) / 0.11) ** 2)
        low = _bandpass_noise(len(t), 120, 650, 5) * env
        mid = _bandpass_noise(len(t), 650, 2600, 19) * np.exp(-((t - 0.24) / 0.08) ** 2)
        return 0.65 * low + 0.45 * mid

    # Stamp thud (low-end body + paper slap)
    def stamp():
        t = np.linspace(0, 0.24, int(SR * 0.24))
        thud = np.sin(2*np.pi * (95 * np.exp(-16 * t) + 45) * t) * np.exp(-20 * t)
        slap = 0.55 * _bandpass_noise(len(t), 500, 3200, 23) * np.exp(-55 * t)
        return thud + slap

    # Mechanical typewriter/stat tick
    def tick():
        t = np.linspace(0, 0.06, int(SR * 0.06))
        return _bandpass_noise(len(t), 1800, 7000, 31) * np.exp(-110 * t)

    get_or_build("chime", chime)
    get_or_build("pop", pop)
    get_or_build("whoosh", whoosh)
    get_or_build("stamp", stamp)
    get_or_build("tick", tick)
    return paths

async def _tts_async(sentences, work_dir):
    import edge_tts
    wavs = []
    for i, item in enumerate(sentences):
        txt = item["text"] if isinstance(item, dict) else item[0]
        rate = item.get("rate", "+2%") if isinstance(item, dict) else "+2%"
        pitch = item.get("pitch", "+0Hz") if isinstance(item, dict) else "+0Hz"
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
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", out_wav],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_wav

def generate_voiceover(sentences, work_dir):
    try:
        asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            return ex.submit(lambda: asyncio.run(_tts_async(sentences, work_dir))).result()
    except RuntimeError:
        return asyncio.run(_tts_async(sentences, work_dir))

def mix_master(voice_wav, sfx_events, duration, work_dir):
    # ZERO constant hum! Sidechain-compressed voice ducking over SFX bus, mastered to -14 LUFS.
    sfx_paths = ensure_sfx_pack(work_dir)
    out_wav = os.path.join(work_dir, "final_audio.wav")
    valid = [(st, k, vol) for (st, k, vol) in sfx_events if k in sfx_paths and 0 <= st < duration]
    if not valid:
        subprocess.run(["ffmpeg", "-y", "-i", voice_wav, "-af", f"apad=whole_dur={duration:.3f},loudnorm=I=-14:TP=-1.5:LRA=11",
                        "-t", f"{duration:.3f}", out_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out_wav

    inputs = ["-i", voice_wav]
    fc = [f"[0:a]apad=whole_dur={duration:.3f},asplit=2[v_sc][v_dry]"]
    slbls = []
    for idx, (st, kind, vol) in enumerate(valid, start=1):
        inputs += ["-i", sfx_paths[kind]]
        fc.append(f"[{idx}:a]volume={vol:.2f},adelay={int(st * 1000)}|{int(st * 1000)}[s{idx}]")
        slbls.append(f"[s{idx}]")
    fc.append(f"{''.join(slbls)}amix=inputs={len(slbls)}:duration=longest:normalize=0,apad=whole_dur={duration:.3f}[sfx_bus]")
    fc.append("[sfx_bus][v_sc]sidechaincompress=threshold=0.05:ratio=4:attack=15:release=180[sfx_duck]")
    fc.append("[v_dry][sfx_duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
    subprocess.run(["ffmpeg", "-y"] + inputs + ["-filter_complex", ";".join(fc), "-map", "[aout]", "-t", f"{duration:.3f}", out_wav],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_wav
