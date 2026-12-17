import difflib, os, re, subprocess, wave
import numpy as np

BAD_END = {"a", "an", "the", "in", "on", "at", "to", "of", "for", "by", "with", "between", "and", "or", "is", "so", "if", "up", "as"}

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def voice_duration(voice_wav):
    with wave.open(voice_wav, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())

def align_script_words(voice_wav, script_text, work_dir):
    # Bypass PyAV av.open(metadata_errors=...) completely via 16 kHz NumPy array
    v16 = os.path.join(work_dir, "v16.wav")
    subprocess.run(["ffmpeg", "-y", "-i", voice_wav, "-ar", "16000", "-ac", "1", v16],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with wave.open(v16, "rb") as wf:
        a16 = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
    from faster_whisper import WhisperModel
    segs, _ = WhisperModel("base.en", device="cpu", compute_type="int8").transcribe(a16, word_timestamps=True)
    stt = [{"w": w.word.strip(), "s": float(w.start), "e": float(w.end)} for s in segs for w in (s.words or [])]
    return map_tokens_to_stt(script_text.split(), stt, voice_duration(voice_wav))

def map_tokens_to_stt(tokens, stt, v_dur):
    # D1/D2: SCRIPT TEXT is the ONLY source of caption words
    sm = difflib.SequenceMatcher(None, [norm(x) for x in tokens], [norm(x["w"]) for x in stt])
    al = [None] * len(tokens)
    for b in sm.get_matching_blocks():
        for k in range(b.size):
            al[b.a + k] = (stt[b.b + k]["s"], stt[b.b + k]["e"])
    for i in range(len(al)):
        if al[i] is None:
            ps = al[i - 1][1] if i > 0 and al[i - 1] else 0.0
            j = i + 1
            while j < len(al) and al[j] is None:
                j += 1
            nt = al[j][0] if j < len(al) else v_dur
            dt = max(0.08, (nt - ps) / max(1, j - i))
            al[i] = (ps, min(v_dur, ps + dt))
    return [{"w": tokens[i], "s": round(al[i][0], 3), "e": round(al[i][1], 3)} for i in range(len(tokens))]

def chunk_captions(words, max_chars=18, max_hold=0.98):
    # D3: 2-4 words, <=18 chars, <=1.0s hold, never end on article/preposition
    chunks, i = [], 0
    while i < len(words):
        bj = min(i + 2, len(words))
        for j in range(min(i + 4, len(words)), i, -1):
            txt = " ".join(w["w"] for w in words[i:j])
            dur = words[j - 1]["e"] - words[i]["s"]
            if len(txt) <= max_chars and dur <= max_hold and (j == len(words) or norm(words[j - 1]["w"]) not in BAD_END):
                bj = j
                break
        chunks.append({
            "t": " ".join(w["w"] for w in words[i:bj]),
            "s": words[i]["s"],
            "e": min(words[bj - 1]["e"], words[i]["s"] + max_hold),
        })
        i = bj
    return chunks
